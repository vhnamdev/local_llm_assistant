#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sound {
    Greeting,
    Happy,
    Gentle,
    Sad,
    Angry,
    Curious,
    Sleepy,
    Surprised,
    Success,
    Failure,
    Warning,
    Thinking,
}

impl Sound {
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Greeting => "greeting.wav", Self::Happy => "happy.wav", Self::Gentle => "gentle.wav",
            Self::Sad => "sad.wav", Self::Angry => "angry.wav", Self::Curious => "curious.wav",
            Self::Sleepy => "sleepy.wav", Self::Surprised => "surprised.wav", Self::Success => "success.wav",
            Self::Failure => "failure.wav", Self::Warning => "warning.wav", Self::Thinking => "thinking.wav",
        }
    }
}

#[derive(Debug)]
pub struct SoundResult {
    pub success: bool,
    pub sound: Sound,
    pub simulated: bool,
}

pub fn play_sound(
    sound: Sound,
) -> Result<SoundResult, String> {

    let file_name = sound.file_name();

    println!("[SOUND] Playing {}", file_name);

    Ok(SoundResult {
        success: true,
        sound,
        simulated: true,
    })
}
