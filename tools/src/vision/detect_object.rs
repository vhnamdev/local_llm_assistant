#[derive(Debug, Clone)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone)]
pub struct Detection {
    pub object_name: String,
    pub confidence: f32,
    pub bbox: BoundingBox,
}

#[derive(Debug)]
pub struct DetectionResult {
    pub success: bool,
    pub found: bool,
    pub detection: Option<Detection>,
}

pub fn detect_object(
    object_name: &str,
    detections: &[Detection],
    min_confidence: f32,
) -> Result<DetectionResult, String> {

    if object_name.trim().is_empty() {
        return Err("Empty object name".to_string());
    }

    if !min_confidence.is_finite()
        || !(0.0..=1.0).contains(&min_confidence)
    {
        return Err("Invalid confidence".to_string());
    }

    let detection = detections
        .iter()
        .filter(|item| {
            item.object_name.eq_ignore_ascii_case(
                object_name.trim()
            )
            && item.confidence.is_finite()
            && item.confidence >= min_confidence
            && item.confidence <= 1.0
        })
        .max_by(|a, b| {
            a.confidence.total_cmp(&b.confidence)
        })
        .cloned();

    Ok(DetectionResult {
        success: true,
        found: detection.is_some(),
        detection,
    })
}