"""OpenCV camera and CCTV MJPEG streaming service."""
from streaming.camera_stream import (
    StreamConfig,
    get_stream_status,
    mjpeg_stream_generator,
    parse_camera_source,
    stop_stream,
)

__all__ = [
    "StreamConfig",
    "get_stream_status",
    "mjpeg_stream_generator",
    "parse_camera_source",
    "stop_stream",
]
