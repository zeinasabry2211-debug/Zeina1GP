"""Document layout — text line detection for OCR preprocessing."""

from layout.line_detection import LineBox, detect_text_lines, get_line_detector_info

__all__ = ["LineBox", "detect_text_lines", "get_line_detector_info"]
