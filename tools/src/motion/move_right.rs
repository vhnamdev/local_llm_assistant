use super::move_sideways::{
    move_sideways,
    MoveSidewaysResult,
};

pub fn move_right(
    speed: f32,
    duration: f32,
) -> Result<MoveSidewaysResult, String> {

    if !speed.is_finite() || speed <= 0.0 {
        return Err("Invalid speed".to_string());
    }

    move_sideways(speed, duration)
}