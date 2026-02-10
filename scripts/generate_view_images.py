"""
generate_view_images.py

提供 `generate_viewpoint_images` 函数：基于训练脚本中的 `validate_video_generation`，
为每个视角生成对应的单帧图片（真值 & 预测）。

用法：在训练/验证流程中调用该函数以保存各视角的单帧图像到指定目录。
"""

import os
import numpy as np
import torch
import einops
import mediapy
from models.pipeline_ctrl_world import CtrlWorldDiffusionPipeline


def generate_viewpoint_images(model, val_dataset, args, train_steps, out_dir, id, accelerator, load_from_dataset=True, select_frame=None):
    """
    为每个视角生成单帧图片并保存到磁盘。

    参数:
    - model: 模型对象（可能是 Accelerator 包装后的模型）。
    - val_dataset: 验证数据集（与 `validate_video_generation` 相同的数据格式）。
    - args: 参数对象，需包含 `video_num`, `debug`, `num_history`, `num_frames`, `decode_chunk_size`, `width`, `height` 等字段。
    - train_steps: 当前训练步数（用于文件命名/目录）。
    - out_dir: 输出根目录。
    - id: 当前并行 id（用于分块选择样本）。
    - accelerator: accelerate 的 Accelerator 实例（用于设备/多卡判断）。
    - load_from_dataset: 若为 False，则函数直接返回（保持与原函数兼容）。
    - select_frame: 可选，指定要保存的帧索引（相对于每个视角序列），默认使用 `args.num_history`。

    返回:
    - saved_files: 保存的文件路径列表。
    """
    if (not load_from_dataset) or (val_dataset is None):
        return []

    device = accelerator.device
    pipeline = model.module.pipeline if accelerator.num_processes > 1 else model.pipeline

    videos_row = args.video_num if not getattr(args, 'debug', False) else 1
    videos_col = 1

    # 选取样本索引（与 validate_video_generation 保持一致的策略）
    batch_id = list(range(0, len(val_dataset), max(1, int(len(val_dataset) / videos_row / videos_col))))
    batch_id = batch_id[int(id * (videos_col)): int((id + 1) * (videos_col))]
    batch_list = [val_dataset.__getitem__(i) for i in batch_id]

    # 组装张量
    video_gt = torch.cat([t['latent'].unsqueeze(0) for i, t in enumerate(batch_list)], dim=0).to(device, non_blocking=True)
    text = [t['text'] for i, t in enumerate(batch_list)]
    actions = torch.cat([t['action'].unsqueeze(0) for i, t in enumerate(batch_list)], dim=0).to(device, non_blocking=True)
    his_latent_gt, future_latent_ft = video_gt[:, :args.num_history], video_gt[:, args.num_history:]
    current_latent = future_latent_ft[:, 0]

    with torch.no_grad():
        bsz = actions.shape[0]
        # action_latent 的编码（支持 model.module / model）
        if accelerator.num_processes > 1:
            action_latent = model.module.action_encoder(actions, text, model.module.tokenizer, model.module.text_encoder, args.frame_level_cond)
        else:
            action_latent = model.action_encoder(actions, text, model.tokenizer, model.text_encoder, args.frame_level_cond)

        _, pred_latents = CtrlWorldDiffusionPipeline.__call__(
            pipeline,
            image=current_latent,
            text=action_latent,
            width=args.width,
            height=int(2 * args.height),
            num_frames=args.num_frames,
            history=his_latent_gt,
            num_inference_steps=args.num_inference_steps,
            decode_chunk_size=args.decode_chunk_size,
            max_guidance_scale=args.guidance_scale,
            fps=args.fps,
            motion_bucket_id=args.motion_bucket_id,
            mask=None,
            output_type='latent',
            return_dict=False,
            frame_level_cond=args.frame_level_cond,
            his_cond_zero=args.his_cond_zero,
        )

    # 将 (b f c (m h) (n w)) -> (b m n) f c h w，保持与 validate 一致
    pred_latents = einops.rearrange(pred_latents, 'b f c (m h) (n w) -> (b m n) f c h w', m=2, n=1)
    video_gt = torch.cat([his_latent_gt, future_latent_ft], dim=1)
    video_gt = einops.rearrange(video_gt, 'b f c (m h) (n w) -> (b m n) f c h w', m=2, n=1)

    # decode latent -> 图片 (按 chunk)
    def decode_latents(latents, pipeline, args):
        # latents: (V, F, C, H, W)
        decoded = []
        V, F = latents.shape[0], latents.shape[1]
        flat = latents.flatten(0, 1)
        decode_kwargs = {}
        for i in range(0, flat.shape[0], args.decode_chunk_size):
            chunk = flat[i:i + args.decode_chunk_size] / pipeline.vae.config.scaling_factor
            decode_kwargs['num_frames'] = chunk.shape[0]
            out = pipeline.vae.decode(chunk, **decode_kwargs).sample
            decoded.append(out)
        decoded = torch.cat(decoded, dim=0)
        decoded = decoded.reshape(V, F, *decoded.shape[1:])
        return decoded

    # 如果需要将通道数转换或做额外处理，这里与原 validate 保持一致
    if video_gt.shape[2] != 3:
        video_gt_decoded = decode_latents(video_gt, pipeline, args)
        pred_decoded = decode_latents(pred_latents, pipeline, args)
    else:
        # 若已经为 3 通道，则直接使用
        video_gt_decoded = video_gt
        pred_decoded = pred_latents

    # 转为 uint8 numpy 数组 (V, F, H, W, 3)
    video_gt_img = ((video_gt_decoded / 2.0 + 0.5).clamp(0, 1) * 255)
    video_gt_img = video_gt_img.to(pipeline.unet.dtype).detach().cpu().numpy().transpose(0, 1, 3, 4, 2).astype(np.uint8)

    pred_img = ((pred_decoded / 2.0 + 0.5).clamp(0, 1) * 255)
    pred_img = pred_img.to(pipeline.unet.dtype).detach().cpu().numpy().transpose(0, 1, 3, 4, 2).astype(np.uint8)

    V, F = video_gt_img.shape[0], video_gt_img.shape[1]
    frame_idx = args.num_history if select_frame is None else select_frame
    if frame_idx >= F:
        frame_idx = 0

    saved_files = []
    save_dir = os.path.join(out_dir, 'views', f'step_{train_steps}')
    os.makedirs(save_dir, exist_ok=True)

    for v in range(V):
        gt_frame = video_gt_img[v, frame_idx]
        pred_frame = pred_img[v, frame_idx]

        fname_gt = os.path.join(save_dir, f'view_{v}_sample_{id}_gt.png')
        fname_pred = os.path.join(save_dir, f'view_{v}_sample_{id}_pred.png')

        # 使用 mediapy 保存图片
        try:
            mediapy.write_image(fname_gt, gt_frame)
            mediapy.write_image(fname_pred, pred_frame)
        except Exception:
            # 回退到 numpy + imageio（若 mediapy 不可用）
            from imageio import imwrite
            imwrite(fname_gt, gt_frame)
            imwrite(fname_pred, pred_frame)

        saved_files.extend([fname_gt, fname_pred])

    return saved_files


if __name__ == '__main__':
    # 快速本地测试示例（仅作为占位，实际依赖训练环境）
    print('此脚本提供函数 generate_viewpoint_images(model, val_dataset, args, ...)，请在训练/验证流程中调用。')
