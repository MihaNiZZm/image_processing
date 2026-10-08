"""Сопоставление локальных признаков ORB и геометрическая фильтрация."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from cv_labs.visualization import to_gray, validate_image


@dataclass(frozen=True)
class FeatureMatchResult:
    """Результат сопоставления двух изображений."""

    keypoints_a: tuple[Any, ...]
    keypoints_b: tuple[Any, ...]
    matches: tuple[Any, ...]
    inlier_mask: np.ndarray
    homography: np.ndarray | None


def _orb_features(image: np.ndarray, max_features: int) -> tuple[tuple[Any, ...], np.ndarray]:
    gray = to_gray(image)
    if gray.dtype != np.uint8:
        raise ValueError("Для ORB требуется изображение dtype=uint8")
    detector = cv2.ORB_create(nfeatures=max_features)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    keypoints = tuple(keypoints)
    if descriptors is None:
        descriptors = np.empty((0, 32), dtype=np.uint8)
    return keypoints, descriptors


def match_orb_images(
    image_a: np.ndarray,
    image_b: np.ndarray,
    max_features: int = 1200,
    ratio_threshold: float | None = 0.75,
    ransac_reproj_threshold: float = 4.0,
) -> FeatureMatchResult:
    """Сопоставить ORB-признаки; ratio test и RANSAC включают улучшенный режим."""
    validate_image(image_a)
    validate_image(image_b)
    if not isinstance(max_features, int) or max_features <= 0:
        raise ValueError("max_features должен быть положительным целым числом")
    if ratio_threshold is not None and not 0 < ratio_threshold < 1:
        raise ValueError("ratio_threshold должен находиться в диапазоне (0, 1)")
    if not np.isfinite(ransac_reproj_threshold) or ransac_reproj_threshold <= 0:
        raise ValueError("ransac_reproj_threshold должен быть положительным")

    keypoints_a, descriptors_a = _orb_features(image_a, max_features)
    keypoints_b, descriptors_b = _orb_features(image_b, max_features)
    if descriptors_a.size == 0 or descriptors_b.size == 0:
        return FeatureMatchResult(
            keypoints_a,
            keypoints_b,
            (),
            np.empty((0,), dtype=bool),
            None,
        )

    if ratio_threshold is None:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = tuple(sorted(matcher.match(descriptors_a, descriptors_b), key=lambda item: item.distance))
        return FeatureMatchResult(
            keypoints_a,
            keypoints_b,
            matches,
            np.ones((len(matches),), dtype=bool),
            None,
        )

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    candidates = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    accepted = [
        first
        for pair in candidates
        if len(pair) == 2
        for first, second in [pair]
        if first.distance < ratio_threshold * second.distance
    ]
    matches = tuple(sorted(accepted, key=lambda item: item.distance))
    if len(matches) < 4:
        return FeatureMatchResult(
            keypoints_a,
            keypoints_b,
            matches,
            np.zeros((len(matches),), dtype=bool),
            None,
        )

    source = np.float32([keypoints_a[item.queryIdx].pt for item in matches]).reshape(-1, 1, 2)
    destination = np.float32([keypoints_b[item.trainIdx].pt for item in matches]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(
        source,
        destination,
        cv2.RANSAC,
        ransac_reproj_threshold,
    )
    inlier_mask = np.zeros((len(matches),), dtype=bool) if mask is None else mask.ravel().astype(bool)
    return FeatureMatchResult(keypoints_a, keypoints_b, matches, inlier_mask, homography)


def draw_feature_matches(
    image_a: np.ndarray,
    image_b: np.ndarray,
    result: FeatureMatchResult,
    inliers_only: bool = False,
) -> np.ndarray:
    """Нарисовать совпадения на новом общем холсте."""
    validate_image(image_a)
    validate_image(image_b)
    matches = result.matches
    if inliers_only:
        matches = tuple(match for match, keep in zip(matches, result.inlier_mask) if keep)
    return cv2.drawMatches(
        image_a,
        list(result.keypoints_a),
        image_b,
        list(result.keypoints_b),
        list(matches),
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
