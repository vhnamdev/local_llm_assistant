//! Metric requests for the closed-loop controller, never open-loop motor execution.
#[derive(Debug, PartialEq)]
pub enum NavigationRequest {
    Move { distance_m: f64 },
    Turn { angle_rad: f64 },
    NavigateTo { goal: [f64; 2] },
    Stop,
    Stay,
}

pub fn navigate_to(goal: [f64; 2]) -> Result<NavigationRequest, String> {
    if goal.iter().any(|v| !v.is_finite() || v.abs() > 5.0) {
        return Err("Operator waypoint must be finite and within the 5m demo map".into());
    }
    Ok(NavigationRequest::NavigateTo { goal })
}

pub fn move_distance(distance_m: f64) -> Result<NavigationRequest, String> {
    if !distance_m.is_finite() || distance_m == 0.0 || distance_m.abs() > 1.0 {
        return Err("Invalid navigation distance".into());
    }
    Ok(NavigationRequest::Move { distance_m })
}

pub fn turn_angle(angle_rad: f64) -> Result<NavigationRequest, String> {
    if !angle_rad.is_finite() || angle_rad == 0.0 || angle_rad.abs() > std::f64::consts::PI {
        return Err("Invalid navigation rotation".into());
    }
    Ok(NavigationRequest::Turn { angle_rad })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_nonfinite_and_out_of_range_targets() {
        for value in [f64::NAN, f64::INFINITY, 0.0, 1.01] {
            assert!(move_distance(value).is_err());
        }
        assert!(turn_angle(std::f64::consts::PI + 0.01).is_err());
        assert_eq!(move_distance(-0.5).unwrap(), NavigationRequest::Move { distance_m: -0.5 });
    }
}
