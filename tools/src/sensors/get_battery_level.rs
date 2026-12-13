#[derive(Debug)]
pub struct BatteryResult {
    pub success: bool,
    pub percentage: f32,
    pub low_battery: bool,
    pub critical_battery: bool,
}

pub fn get_battery_level(
    reading: Option<f32>,
) -> Result<BatteryResult, String> {

    let percentage = reading.ok_or_else(|| {
        "Battery sensor unavailable".to_string()
    })?;

    if !percentage.is_finite()
        || !(0.0..=100.0).contains(&percentage)
    {
        return Err("Invalid battery level".to_string());
    }

    Ok(BatteryResult {
        success: true,
        percentage,
        low_battery: percentage <= 20.0,
        critical_battery: percentage <= 10.0,
    })
}
