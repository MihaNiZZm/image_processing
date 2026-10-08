"""Переиспользуемые функции для лабораторных работ по OpenCV."""

from cv_labs.contours import (
    ObjectMeasurement,
    classify_object_size,
    detect_edges,
    draw_all_contours,
    draw_object_measurement,
    find_external_contours,
    select_largest_object,
)
from cv_labs.features import (
    adjust_brightness_contrast,
    draw_keypoints,
    harris_corners,
    shi_tomasi_corners,
    warp_affine,
    warp_perspective,
)
from cv_labs.filtering import (
    add_gaussian_noise,
    add_uniform_noise,
    apply_custom_kernel,
    calculate_psnr,
    gaussian_filter,
    laplacian_edges,
    median_filter,
    sobel_edges,
)
from cv_labs.hough import detect_line_segments, draw_line_segments
from cv_labs.matching import FeatureMatchResult, draw_feature_matches, match_orb_images
from cv_labs.optical_flow import OpticalFlowResult, detect_track_points, draw_flow_tracks, track_lucas_kanade
from cv_labs.roads import RoadDetectionResult, detect_roads, draw_road_overlay, road_color_candidates
from cv_labs.segmentation import WatershedResult, draw_watershed_boundaries, watershed_segment
from cv_labs.stereogram import generate_autostereogram, shape_depth_map, text_depth_map
from cv_labs.thresholding import adaptive_threshold, otsu_threshold
from cv_labs.visualization import load_image, to_gray, to_rgb

__all__ = [
    "ObjectMeasurement",
    "FeatureMatchResult",
    "OpticalFlowResult",
    "RoadDetectionResult",
    "WatershedResult",
    "adaptive_threshold",
    "add_gaussian_noise",
    "add_uniform_noise",
    "adjust_brightness_contrast",
    "apply_custom_kernel",
    "calculate_psnr",
    "classify_object_size",
    "detect_edges",
    "detect_track_points",
    "detect_roads",
    "detect_line_segments",
    "draw_all_contours",
    "draw_keypoints",
    "draw_line_segments",
    "draw_feature_matches",
    "draw_flow_tracks",
    "draw_road_overlay",
    "draw_watershed_boundaries",
    "draw_object_measurement",
    "find_external_contours",
    "gaussian_filter",
    "generate_autostereogram",
    "harris_corners",
    "laplacian_edges",
    "load_image",
    "median_filter",
    "match_orb_images",
    "otsu_threshold",
    "road_color_candidates",
    "select_largest_object",
    "shi_tomasi_corners",
    "shape_depth_map",
    "sobel_edges",
    "to_gray",
    "to_rgb",
    "track_lucas_kanade",
    "text_depth_map",
    "warp_affine",
    "warp_perspective",
    "watershed_segment",
]
