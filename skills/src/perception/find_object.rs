use nimo_tools::vision::{
    detect_object,
    Detection,
    DetectionResult,
};

use nimo_tools::communication::{
    play_sound,
    Sound,
};

pub fn find_object(
    object_name: &str,
    detections: &[Detection],
) -> Result<DetectionResult, String> {

    println!(
        "[SKILL] Finding {}",
        object_name
    );

    let result = detect_object(
        object_name,
        detections,
        0.5,
    )?;

    if result.found {
        play_sound(Sound::Success)?;
    } else {
        play_sound(Sound::Failure)?;
    }

    Ok(result)
}