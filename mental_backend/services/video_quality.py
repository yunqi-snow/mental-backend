from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..schemas import VideoQualityReport


class VideoQualityAnalyzer:
    """Extract non-diagnostic quality and motion statistics from a video."""

    def analyze(self, video_path: Path, max_samples: int = 160) -> VideoQualityReport:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return VideoQualityReport(
                readable=False,
                frameCount=0,
                fps=0.0,
                durationSeconds=0.0,
                sampledFrames=0,
                meanMotion=0.0,
                darkFrameRatio=1.0,
                blurryFrameRatio=1.0,
                warnings=["视频文件无法读取"],
            )

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        duration = frame_count / fps if fps > 0 else 0.0
        step = max(1, frame_count // max_samples) if frame_count else 1

        sampled = 0
        dark = 0
        blurry = 0
        motions: list[float] = []
        previous_gray = None

        for index in range(0, frame_count or max_samples, step):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                continue
            sampled += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < 35:
                dark += 1
            if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 60:
                blurry += 1
            if previous_gray is not None:
                diff = cv2.absdiff(gray, previous_gray)
                motions.append(float(np.mean(diff)) / 255.0)
            previous_gray = gray
            if sampled >= max_samples:
                break

        capture.release()
        warnings = []
        if duration < 6:
            warnings.append("视频短于 6 秒，无法形成完整模型窗口")
        if sampled == 0:
            warnings.append("视频没有可采样帧")
        if fps and fps < 15:
            warnings.append("帧率偏低，可能影响姿态、眨眼和注视特征")
        dark_ratio = dark / sampled if sampled else 1.0
        blur_ratio = blurry / sampled if sampled else 1.0
        if dark_ratio > 0.35:
            warnings.append("暗帧比例偏高，可能影响面部与姿态特征")
        if blur_ratio > 0.45:
            warnings.append("模糊帧比例偏高，可能影响关键点特征")

        return VideoQualityReport(
            readable=sampled > 0,
            frameCount=frame_count,
            fps=fps,
            durationSeconds=duration,
            sampledFrames=sampled,
            meanMotion=float(np.mean(motions)) if motions else 0.0,
            darkFrameRatio=dark_ratio,
            blurryFrameRatio=blur_ratio,
            warnings=warnings,
        )

