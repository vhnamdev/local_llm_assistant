#[derive(Debug)]
pub struct MoveBackwardResult{
    pub success: bool,
    pub speed: f32,
    pub duration: f32,
    pub distance: f32,
    pub linear_x: f32,
    pub simulated: bool,
}

pub fn move_backward(speed:f32, duration:f32,)-> Result<MoveBackwardResult, String>{

    // Validate speed
    if !speed.is_finite() || speed <= 0.0 || speed > 0.3{
        return Err(String::from("Invalid speed"));
    }

    // Validate duration
    if !duration.is_finite() || duration <= 0.0 || duration > 5.0{
        return Err(String::from("Invalid duration"));
    }

    // Calculate theoretical distance
    let distance = speed * duration;
    let linear_x = -speed;
    // Mock hardware execution
    println!(
        "[MOTION] Moving backward at {} m/s for  {} second",
        speed, duration
    );

    Ok(MoveBackwardResult{
        success:true,
        speed,
        duration,
        distance,
        linear_x,
        simulated:true,
    })
}
