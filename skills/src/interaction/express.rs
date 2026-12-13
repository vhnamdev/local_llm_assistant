use nimo_tools::communication::{
    play_sound,
    Sound,
    SoundResult,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Emotion {
    Happy,
    Gentle,
    Sad,
    Angry,
    Curious,
    Sleepy,
    Surprised,
}

pub fn express(
    emotion: Emotion,
) -> Result<SoundResult, String> {

    println!("[SKILL] Expressing {:?}", emotion);

    let sound = emotion_sound(emotion);

    let result = play_sound(sound)?;

    Ok(result)
}

pub fn emotion_sound(emotion: Emotion) -> Sound {
    match emotion {
        Emotion::Happy => Sound::Happy,
        Emotion::Gentle => Sound::Gentle,
        Emotion::Sad => Sound::Sad,
        Emotion::Angry => Sound::Angry,
        Emotion::Curious => Sound::Curious,
        Emotion::Sleepy => Sound::Sleepy,
        Emotion::Surprised => Sound::Surprised,
    }
}
