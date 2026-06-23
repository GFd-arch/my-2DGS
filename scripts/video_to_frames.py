#!/usr/bin/env python3
"""从视频提取帧并保存为图片序列的简单工具。

用法示例:
  python scripts/video_to_frames.py --input video.mp4 --output_dir input/images --fps 2

该脚本不会生成相机位姿（poses）。要用于训练，你需要对提取的帧运行 COLMAP（或提供相机位姿）。
"""
import os
import cv2
import argparse


def parse_args():
    p = argparse.ArgumentParser(description="Extract frames from video to image sequence")
    p.add_argument("--input", required=True, help="input video file")
    p.add_argument("--output_dir", required=True, help="output directory for frames")
    p.add_argument("--fps", type=float, default=None, help="target frames per second to extract (mutually exclusive with --step)")
    p.add_argument("--step", type=int, default=None, help="save every Nth frame (mutually exclusive with --fps)")
    p.add_argument("--max_frames", type=int, default=None, help="maximum number of frames to save")
    p.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W","H"), help="optional resize (width height)")
    return p.parse_args()


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    frames_dir = os.path.join(args.output_dir, "input")
    ensure_dir(frames_dir)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {args.input}")

    input_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if args.fps is not None and args.step is not None:
        raise SystemExit("只指定 --fps 或 --step 之一")

    if args.fps is not None:
        if args.fps <= 0:
            raise SystemExit("--fps 必须为正数")
        step = max(1, int(round(input_fps / args.fps)))
    else:
        step = args.step or 1

    idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            if args.resize:
                frame = cv2.resize(frame, (args.resize[0], args.resize[1]))
            out_name = os.path.join(frames_dir, f"{saved:06d}.png")
            cv2.imwrite(out_name, frame)
            saved += 1
            if args.max_frames and saved >= args.max_frames:
                break
        idx += 1

    cap.release()
    print(f"提取完成: 保存 {saved} 帧 到 {frames_dir} (总帧数: {total_frames}, 输入fps: {input_fps:.2f}, step: {step})")


if __name__ == '__main__':
    main()
