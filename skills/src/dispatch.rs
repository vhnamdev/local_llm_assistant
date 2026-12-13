//! Strict SLM action boundary. Returning a request is not task completion.
use nimo_tools::motion::navigation::NavigationRequest;
use serde_json::{Value, json};
use crate::navigation;

pub const SCHEMA: &str = include_str!("../action_schema.json");

pub fn dispatch(request: &Value) -> Result<Value, String> {
    let input = request.as_object().ok_or("Expected request object")?;
    if input.len() != 2 || !input.contains_key("arm_available") {
        return Err("Expected action or operator_goal, and arm_available".into());
    }
    let arm = input["arm_available"].as_bool().ok_or("Expected boolean arm state")?;
    if let Some(goal) = input.get("operator_goal") {
        let values = goal.as_array().ok_or("Expected XY waypoint")?;
        if values.len() != 2 { return Err("Expected two waypoint coordinates".into()); }
        let mut xy = [0.0; 2];
        for i in 0..2 { xy[i] = values[i].as_f64().ok_or("Expected numeric waypoint coordinate")?; }
        return match navigation::navigate_to(xy)? {
            NavigationRequest::NavigateTo { goal } => Ok(json!({"kind":"navigate_to","goal":goal})),
            _ => Err("Invalid waypoint tool result".into()),
        };
    }
    if !input.contains_key("action") { return Err("Missing action".into()); }
    let action = input["action"].as_object().ok_or("Expected action object")?;
    if action.len() != 2 || !action.contains_key("skill") || !action.contains_key("args") {
        return Err("Expected only skill and args".into());
    }
    let skill = action["skill"].as_str().ok_or("Invalid skill type")?;
    let args = action["args"].as_object().ok_or("Expected args object")?;
    let registry: Value = serde_json::from_str(SCHEMA).map_err(|e| e.to_string())?;
    let schema = registry["schema"][skill].as_object().ok_or("Unknown skill")?;
    if args.len() != schema.len() {
        return Err("Invalid argument names".into());
    }
    for (key, allowed) in schema {
        let value = args.get(key).ok_or("Missing argument")?;
        if !allowed.as_array().ok_or("Invalid registry")?.contains(value) {
            return Err(format!("Invalid argument: {key}"));
        }
    }
    if !arm && registry["arm_skills"].as_array().unwrap().iter().any(|s| s.as_str() == Some(skill)) {
        return Err("Arm unavailable".into());
    }
    let command = match skill {
        "greet" => return Ok(json!({"kind":"sound","file":nimo_tools::communication::Sound::Greeting.file_name()})),
        "express" => {
            use crate::interaction::{emotion_sound, Emotion};
            let emotion = match args["emotion"].as_str().unwrap() {
                "happy" => Emotion::Happy, "gentle" => Emotion::Gentle, "curious" => Emotion::Curious,
                _ => return Err("Unsupported emotion".into()),
            };
            return Ok(json!({"kind":"sound","file":emotion_sound(emotion).file_name()}));
        }
        "move" => navigation::move_skill(args["direction"].as_str().unwrap(), args["distance_cm"].as_i64().ok_or("Invalid integer distance")?)?,
        "turn" => navigation::turn_skill(args["direction"].as_str().unwrap(), args["angle_deg"].as_i64().ok_or("Invalid integer angle")?)?,
        "stop" => navigation::stop_skill(),
        "stay" => navigation::stay_skill(),
        "no_action" => return Ok(json!({"kind":"no_action","reason":args["reason"]})),
        _ => return Ok(json!({"kind":"skill_not_connected","skill":skill})),
    };
    Ok(match command {
        NavigationRequest::Move { distance_m } => json!({"kind":"move","distance_m":distance_m}),
        NavigationRequest::Turn { angle_rad } => json!({"kind":"turn","angle_rad":angle_rad}),
        NavigationRequest::Stop => json!({"kind":"stop"}),
        NavigationRequest::Stay => json!({"kind":"stay"}),
        NavigationRequest::NavigateTo { goal } => json!({"kind":"navigate_to","goal":goal}),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request(action: Value) -> Value { json!({"action":action,"arm_available":false}) }

    #[test]
    fn signed_metric_requests_and_no_fake_completion() {
        assert_eq!(dispatch(&request(json!({"skill":"move","args":{"direction":"backward","distance_cm":50}}))).unwrap(),
                   json!({"kind":"move","distance_m":-0.5}));
        let turn = dispatch(&request(json!({"skill":"turn","args":{"direction":"right","angle_deg":180}}))).unwrap();
        assert_eq!(turn["angle_rad"], json!(-std::f64::consts::PI));
        for skill in ["stop", "stay"] {
            assert_eq!(dispatch(&request(json!({"skill":skill,"args":{}}))).unwrap(), json!({"kind":skill}));
        }
    }

    #[test]
    fn rejects_types_extra_keys_capabilities_and_invalid_enum_values() {
        for action in [
            json!({"skill":"move","args":{"direction":"forward","distance_cm":true}}),
            json!({"skill":"move","args":{"direction":"forward","distance_cm":50.0}}),
            json!({"skill":"move","args":{"direction":"forward","distance_cm":51}}),
            json!({"skill":"stop","args":{"extra":0}}),
            json!({"skill":"stop","args":{},"extra":0}),
            json!({"skill":"pick_object","args":{"object":"cup","color":"blue"}}),
            json!({"skill":"unknown","args":{}}),
        ] { assert!(dispatch(&request(action)).is_err()); }
    }

    #[test]
    fn no_action_and_missing_adapters_stay_rejections() {
        assert_eq!(dispatch(&request(json!({"skill":"no_action","args":{"reason":"unsafe"}}))).unwrap()["kind"], "no_action");
        assert_eq!(dispatch(&request(json!({"skill":"find_object","args":{"object":"ball","color":"red"}}))).unwrap()["kind"], "skill_not_connected");
    }

    #[test]
    fn operator_waypoint_is_separate_from_trained_action_schema() {
        assert_eq!(dispatch(&json!({"operator_goal":[1.5,-0.5],"arm_available":false})).unwrap(),
                   json!({"kind":"navigate_to","goal":[1.5,-0.5]}));
        for goal in [json!([true,0]),json!([6,0]),json!([0]),json!("1,0")] {
            assert!(dispatch(&json!({"operator_goal":goal,"arm_available":false})).is_err());
        }
        assert!(dispatch(&json!({"operator_goal":[0,0],"action":{"skill":"stop","args":{}},"arm_available":false})).is_err());
    }

    #[test]
    fn greeting_and_emotions_resolve_to_nonverbal_wavs() {
        assert_eq!(dispatch(&request(json!({"skill":"greet","args":{}}))).unwrap(),json!({"kind":"sound","file":"greeting.wav"}));
        for emotion in ["happy","gentle","curious"] {
            assert_eq!(dispatch(&request(json!({"skill":"express","args":{"emotion":emotion}}))).unwrap(),
                       json!({"kind":"sound","file":format!("{emotion}.wav")}));
        }
    }
}
