use nimo_tools::sensors::get_battery_level;

use nimo_tools::communication::{
    play_sound,
    Sound,
};

#[derive(Debug)]
pub struct StatusResult {
    pub success: bool,
    pub battery_percentage: f32,
    pub low_battery: bool,
    pub ready_by_battery: bool,
}

pub fn status(
    battery_reading: Option<f32>,
) -> Result<StatusResult, String> {

    println!("[SKILL] Checking robot status");

    let battery = get_battery_level(
        battery_reading
    )?;

    let ready_by_battery = !battery.low_battery;

    if battery.low_battery {
        play_sound(Sound::Warning)?;
    } else {
        play_sound(Sound::Success)?;
    }

    Ok(StatusResult {
        success: true,
        battery_percentage: battery.percentage,
        low_battery: battery.low_battery,
        ready_by_battery,
    })
}