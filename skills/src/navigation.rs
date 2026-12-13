//! Navigation skills delegate to metric tools and await feedback from RL/MPC.
use nimo_tools::motion::navigation::{self, NavigationRequest};

pub fn move_skill(direction: &str, distance_cm: i64) -> Result<NavigationRequest, String> {
    if ![10, 20, 30, 50, 100].contains(&distance_cm) {
        return Err("Distance outside current SLM schema".into());
    }
    let sign = match direction {
        "forward" => 1.0,
        "backward" => -1.0,
        _ => return Err("Invalid move direction".into()),
    };
    navigation::move_distance(sign * distance_cm as f64 / 100.0)
}

pub fn turn_skill(direction: &str, angle_deg: i64) -> Result<NavigationRequest, String> {
    if ![15, 30, 45, 90, 180].contains(&angle_deg) {
        return Err("Angle outside current SLM schema".into());
    }
    let sign = match direction {
        "left" => 1.0,
        "right" => -1.0,
        _ => return Err("Invalid turn direction".into()),
    };
    navigation::turn_angle(sign * (angle_deg as f64).to_radians())
}

pub fn stop_skill() -> NavigationRequest { NavigationRequest::Stop }
pub fn stay_skill() -> NavigationRequest { NavigationRequest::Stay }

pub fn navigate_to(goal: [f64; 2]) -> Result<NavigationRequest, String> {
    navigation::navigate_to(goal)
}
