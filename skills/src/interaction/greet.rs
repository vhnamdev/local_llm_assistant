use nimo_tools::communication::{
    play_sound,
    Sound,
    SoundResult,
};

pub fn greet() -> Result<SoundResult, String> {

    println!("[SKILL] Greeting user");

    let result = play_sound(Sound::Greeting)?;

    Ok(result)
}