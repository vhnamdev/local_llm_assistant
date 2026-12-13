//! One bounded JSON request per invocation; stdout is exclusively the response.
use std::io::{self, Read};
use serde_json::{Value, json};

fn main() {
    let mut input = String::new();
    let result = (|| -> Result<Value, String> {
        io::stdin().take(16385).read_to_string(&mut input).map_err(|e| e.to_string())?;
        if input.len() > 16384 { return Err("Request too large".into()); }
        let request: Value = serde_json::from_str(&input).map_err(|e| e.to_string())?;
        nimo_skills::dispatch::dispatch(&request)
    })();
    match result {
        Ok(command) => println!("{}", json!({"ok":true,"command":command})),
        Err(error) => {
            println!("{}", json!({"ok":false,"error":error}));
            std::process::exit(1);
        }
    }
}
