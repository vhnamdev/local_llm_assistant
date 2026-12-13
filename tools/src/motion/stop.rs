#[derive(Debug)]
pub struct StopResult {
    pub success: bool,
    pub linear_x: f32,
    pub linear_y: f32,
    pub angular_z: f32,
    pub simulated: bool,
}

pub fn stop() -> Result<StopResult, String> {

    println!("[MOTION] Stop requested");

    Ok(StopResult {
        success: true,
        linear_x: 0.0,
        linear_y: 0.0,
        angular_z: 0.0,
        simulated: true,
    })
}