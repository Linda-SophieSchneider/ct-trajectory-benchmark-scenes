from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .csg import trace_ray
from .geometry import Ray
from .scene import ROI, Scene
from .trajectories import View


DEFAULT_PHOTON_COUNT = 1.0e5


@dataclass(frozen=True)
class Evaluation:
    roi_names: list[str]
    view_names: list[str]
    visibility: np.ndarray
    transmission: np.ndarray
    blocker_length: np.ndarray
    object_length: np.ndarray

    def to_dict(self) -> dict[str, object]:
        return {
            "roi_names": self.roi_names,
            "view_names": self.view_names,
            "visibility": self.visibility.tolist(),
            "transmission": self.transmission.tolist(),
            "blocker_length": self.blocker_length.tolist(),
            "object_length": self.object_length.tolist(),
        }


def evaluate_scene(
    scene: Scene,
    views: list[View],
    transmission_threshold: float = 0.25,
    blocker_mu_threshold: float = 0.15,
) -> Evaluation:
    visibility = np.zeros((len(scene.rois), len(views)), dtype=float)
    transmission = np.zeros_like(visibility)
    blocker_length = np.zeros_like(visibility)
    object_length = np.zeros_like(visibility)
    shapes = list(scene.shapes)
    blocker_names = {shape.name for shape in shapes if shape.mu >= blocker_mu_threshold}

    for roi_idx, roi in enumerate(scene.rois):
        sample_points = roi.sample_points()
        for view_idx, view in enumerate(views):
            transmissions = []
            blocker_lengths = []
            object_lengths = []
            for point in sample_points:
                ray = Ray.through(view.source, point)
                path = trace_ray(shapes, ray.origin, ray.direction)
                transmissions.append(path.transmission)
                blocker_lengths.append(
                    sum(length for name, length in path.length_by_shape.items() if name in blocker_names)
                )
                object_lengths.append(path.total_length)

            transmission[roi_idx, view_idx] = float(np.mean(transmissions))
            blocker_length[roi_idx, view_idx] = float(np.mean(blocker_lengths))
            object_length[roi_idx, view_idx] = float(np.mean(object_lengths))
            visibility[roi_idx, view_idx] = float(transmission[roi_idx, view_idx] >= transmission_threshold)

    return Evaluation(
        roi_names=[roi.name for roi in scene.rois],
        view_names=[view.name for view in views],
        visibility=visibility,
        transmission=transmission,
        blocker_length=blocker_length,
        object_length=object_length,
    )


@dataclass(frozen=True)
class FeatureEvaluation:
    """Per-defect, per-view detectability.

    ``contrast`` is the perturbation the defect causes in the line integral,
    |mu_defect - mu_host| * effective path length through the defect. ``cnr`` weights
    it by the Poisson noise of the surviving photons on that ray, so a defect behind a
    strong absorber loses detectability without ever being hard-masked.
    """

    feature_names: list[str]
    view_names: list[str]
    contrast: np.ndarray
    contrast_max: np.ndarray
    transmission: np.ndarray
    cnr: np.ndarray
    cnr_max: np.ndarray
    photon_count: float

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_names": self.feature_names,
            "view_names": self.view_names,
            "photon_count": self.photon_count,
            "contrast": self.contrast.tolist(),
            "contrast_max": self.contrast_max.tolist(),
            "transmission": self.transmission.tolist(),
            "cnr": self.cnr.tolist(),
            "cnr_max": self.cnr_max.tolist(),
        }

    def best_view_per_feature(self) -> dict[str, tuple[str, float]]:
        result: dict[str, tuple[str, float]] = {}
        for index, name in enumerate(self.feature_names):
            if not self.view_names:
                continue
            best = int(np.argmax(self.cnr_max[index]))
            result[name] = (self.view_names[best], float(self.cnr_max[index, best]))
        return result


def evaluate_features(
    scene: Scene,
    views: list[View],
    photon_count: float = DEFAULT_PHOTON_COUNT,
) -> FeatureEvaluation:
    shapes = list(scene.shapes)
    n_features = len(scene.features)
    n_views = len(views)
    contrast = np.zeros((n_features, n_views), dtype=float)
    contrast_max = np.zeros_like(contrast)
    transmission = np.zeros_like(contrast)
    cnr = np.zeros_like(contrast)
    cnr_max = np.zeros_like(contrast)

    for feature_idx, feature in enumerate(scene.features):
        member_shapes = scene.feature_shapes(feature)
        member_names = {shape.name for shape in member_shapes}
        if not member_shapes:
            continue
        per_shape = max(1, feature.samples // len(member_shapes))
        sample_points = np.concatenate(
            [shape.interior_points(per_shape) for shape in member_shapes], axis=0
        )

        for view_idx, view in enumerate(views):
            contrasts = []
            transmissions = []
            cnrs = []
            for point in sample_points:
                ray = Ray.through(view.source, point)
                path = trace_ray(shapes, ray.origin, ray.direction)
                signal = sum(
                    value for name, value in path.contrast_by_shape.items() if name in member_names
                )
                detected = photon_count * path.transmission
                contrasts.append(signal)
                transmissions.append(path.transmission)
                cnrs.append(signal * float(np.sqrt(detected)))

            contrast[feature_idx, view_idx] = float(np.mean(contrasts))
            contrast_max[feature_idx, view_idx] = float(np.max(contrasts))
            transmission[feature_idx, view_idx] = float(np.mean(transmissions))
            cnr[feature_idx, view_idx] = float(np.mean(cnrs))
            cnr_max[feature_idx, view_idx] = float(np.max(cnrs))

    return FeatureEvaluation(
        feature_names=[feature.name for feature in scene.features],
        view_names=[view.name for view in views],
        contrast=contrast,
        contrast_max=contrast_max,
        transmission=transmission,
        cnr=cnr,
        cnr_max=cnr_max,
        photon_count=photon_count,
    )


def weighted_roi_average(values: np.ndarray, rois: tuple[ROI, ...]) -> float:
    weights = np.asarray([roi.priority for roi in rois], dtype=float)
    per_roi = values.mean(axis=1)
    return float(np.average(per_roi, weights=weights))
