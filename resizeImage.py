"""将训练样本批量缩放至 100×100。原作者 zhanmging。"""

import argparse
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


IMAGE_DIR = Path(__file__).resolve().parent / "image"
IMAGE_SIZE = (100, 100)
WINDOW_NAME = "Resize"


def save_image(output_path, image):
    ok, encoded = cv2.imencode(output_path.suffix.lower(), image)
    if not ok:
        raise ValueError("无法编码图像")

    # 写完后再替换目标文件，避免留下写了一半的样本。
    temporary_file = NamedTemporaryFile(dir=output_path.parent, delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            temporary_file.write(encoded.tobytes())
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def resize_images(input_dir, output_dir, preview=False):
    if not input_dir.is_dir():
        raise ValueError(f"输入目录不存在：{input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("输入和输出必须使用不同的目录")
    output_dir.mkdir(parents=True, exist_ok=True)

    succeeded = failed = 0
    window_opened = False
    try:
        for image_path in sorted(input_dir.iterdir()):
            if not image_path.is_file():
                continue

            try:
                # 通过字节解码，兼容 Windows 下的中文目录和文件名。
                data = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("无法解码图像")
                resized = cv2.resize(image, IMAGE_SIZE)
                save_image(output_dir / image_path.name, resized)
            except (OSError, ValueError, cv2.error) as error:
                failed += 1
                print(f"处理失败 {image_path}：{error}", file=sys.stderr)
                continue

            succeeded += 1
            if preview:
                cv2.imshow(WINDOW_NAME, resized)
                window_opened = True
                cv2.waitKey(1)
    finally:
        if window_opened:
            cv2.destroyWindow(WINDOW_NAME)

    return succeeded, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=IMAGE_DIR / "positive", help="源图片目录")
    parser.add_argument(
        "--output", type=Path, default=IMAGE_DIR / "resized_positive", help="输出目录"
    )
    parser.add_argument("--preview", action="store_true", help="预览缩放后的图片")
    args = parser.parse_args()

    try:
        succeeded, failed = resize_images(args.input, args.output, args.preview)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"图片预处理失败：{error}\n")

    print(f"转换完成，成功 {succeeded} 张，失败 {failed} 张。")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
