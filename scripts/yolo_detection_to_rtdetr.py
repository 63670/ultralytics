"""Convert YOLO detection labels to COCO annotations for RT-DETR training."""

from yolo_detection_to_coco import main


if __name__ == "__main__":
    main(for_rtdetr=True)
