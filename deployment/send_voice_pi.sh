#!/bin/sh
# Run on the Linux laptop that owns the microphone, including via an SSH terminal.
#   sh deployment/send_voice_pi.sh --drive          keep listening: Enter, speak, NIMO acts, repeat (Ctrl+C quits)
#   sh deployment/send_voice_pi.sh [--drive] FILE   send one recording once
# A command NIMO does not understand or cannot do only plays a sound; the loop keeps going.
set -eu
host=pi@raspberrypi.local
drive=
wav=
if [ "${1:-}" = --drive ]; then
    drive=--drive
    shift
fi
if [ "$#" -gt 1 ]; then
    echo "Usage: sh deployment/send_voice_pi.sh [--drive] [recording.wav]" >&2
    exit 2
fi
sounds=$(dirname "$(readlink -f "$0")")/../mouth/sounds
local_folder=$(mktemp -d)
control=$local_folder/ssh
remote_dir=
ssh_opts="-S $control -o BatchMode=yes -o StrictHostKeyChecking=yes"
remove_remote() {
    if [ -n "$remote_dir" ]; then
        ssh -n $ssh_opts "$host" "rm -f '$remote_dir/command.wav'; rmdir '$remote_dir'" || true
        remote_dir=
    fi
}
cleanup() {
    remove_remote
    if [ -S "$control" ]; then
        ssh -S "$control" -O exit "$host" >/dev/null 2>&1 || true
    fi
    rm -f "$local_folder/command.wav"
    rmdir "$local_folder"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
connect() {
    # (Re)open the shared SSH connection; the Pi may have been rebooted between commands.
    if ! ssh -S "$control" -O check "$host" >/dev/null 2>&1; then
        rm -f "$control"
        ssh -fN -o ControlMaster=yes -o ControlPath="$control" -o StrictHostKeyChecking=yes "$host"
    fi
}
# Send $wav, run it on the Pi; returns the Pi's status (0 done, 3 not understood, other = failed).
send() {
    connect || return 1
    remote_dir=$(ssh $ssh_opts "$host" 'mktemp -d /tmp/nimo-voice-XXXXXXXX') || return 1
    case "$remote_dir" in
        /tmp/nimo-voice-*) ;;
        *) remote_dir=; return 1 ;;
    esac
    case "${remote_dir##*/}" in
        *[!a-zA-Z0-9-]*) remote_dir=; return 1 ;;
    esac
    scp -q -o ControlPath="$control" -o BatchMode=yes -o StrictHostKeyChecking=yes -- "$wav" "$host:$remote_dir/command.wav" || return 1
    status=0
    if [ -n "$drive" ]; then
        ssh -t $ssh_opts "$host" "~/nimo/voice-mission '$remote_dir/command.wav' --drive" || status=$?
    else
        ssh -T $ssh_opts "$host" "~/nimo/voice-mission '$remote_dir/command.wav'" || status=$?
    fi
    remove_remote
    return $status
}
# The Pi has no speaker: NIMO's sounds play on this laptop.
react() {
    case $1 in
        0) aplay -q "$sounds/success.wav" || true ;;
        3) aplay -q "$sounds/unsure.wav" || true ;;  # did not understand: say it again
        *) aplay -q "$sounds/failure.wav" || true ;;
    esac
}
if [ "$#" -eq 1 ]; then
    wav=$1
    test -s "$wav"
    status=0; send || status=$?
    [ -z "$drive" ] || react $status
    exit $status
fi
wav=$local_folder/command.wav
while :; do
    printf '\nPress Enter, then say the command (5 seconds). Ctrl+C quits. '
    read -r answer || exit 0
    rm -f "$wav"
    if ! arecord -q -t wav -f S16_LE -c 1 -r 16000 -d 5 "$wav" || ! [ -s "$wav" ]; then
        echo "Recording failed; check the microphone." >&2
        react 1
        continue
    fi
    status=0; send || status=$?
    if [ -n "$drive" ]; then react $status; elif [ $status -ne 0 ]; then echo "(status $status)"; fi
done
