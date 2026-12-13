#[derive(Debug)]
pub struct MoveSidewaysResult {
    pub success: bool,
    pub speed: f32,
    pub duration: f32,
    pub distance: f32,
    pub linear_y: f32,
    pub simulated: bool,
}

pub(super) fn move_sideways(
    linear_y: f32,
    duration: f32,
) -> Result<MoveSidewaysResult, String> {

    let speed = linear_y.abs();

    if !speed.is_finite() || speed <= 0.0 || speed > 0.3 {
        return Err("Invalid speed".to_string());
    }

    if !duration.is_finite()
        || duration <= 0.0
        || duration > 5.0
    {
        return Err("Invalid duration".to_string());
    }

    let distance = speed * duration;

    println!(
        "[MOTION] Sideways velocity: {} m/s",
        linear_y
    );

    Ok(MoveSidewaysResult {
        success: true,
        speed,
        duration,
        distance,
        linear_y,
        simulated: true,
    })
}