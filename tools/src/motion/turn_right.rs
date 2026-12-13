use super::rotate::{rotate, RotateResult};

pub fn turn_right(
    angle_deg: f32,
    angular_speed_deg: f32,
) -> Result<RotateResult, String> {

    if !angle_deg.is_finite() || angle_deg <= 0.0 {
        return Err(String::from("Invalid right turn angle"));
    }

    rotate(-angle_deg, angular_speed_deg)
}