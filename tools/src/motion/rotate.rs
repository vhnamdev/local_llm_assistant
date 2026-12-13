#[derive(Debug)]
pub struct RotateResult {
    pub success: bool,
    pub angle_deg: f32,
    pub angular_speed_deg: f32,
    pub angular_z: f32,
    pub duration: f32,
    pub simulated: bool,
}

pub fn rotate(angle_deg: f32, angular_speed_deg: f32, )-> Result<RotateResult, String>{

    // Validate rotation angle
    if !angle_deg.is_finite() || angle_deg == 0.0 || angle_deg.abs() > 360.0 {
        return Err(String::from("Invalid rotation angle"));
    }

    // Validate angular speed
    if !angular_speed_deg.is_finite() || angular_speed_deg <= 0.0 || angular_speed_deg > 90.0 {
        return Err(String::from("Invalid angular speed"))
    }

    // Calculate theoretical rotation duration
    let duration = angle_deg.abs() / angular_speed_deg;

    if !duration.is_finite() || duration > 5.0{
        return Err(String::from("Invalid rotation duration"));
    }

    // Convert angular velocity to radians per second
    let angular_z = angular_speed_deg.to_radians() * angle_deg.signum();

    println!(
        "[MOTION] Rotating {} degrees at {} deg/s",
        angle_deg, angular_speed_deg
    );

    Ok(RotateResult {
        success: true,
        angle_deg,
        angular_speed_deg,
        angular_z,
        duration,
        simulated:true,
    })
}
