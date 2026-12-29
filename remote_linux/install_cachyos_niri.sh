#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if (( EUID == 0 )); then echo 'Run as the Niri login user, not root.' >&2; exit 1; fi
sudo pacman -S --needed python python-evdev python-pillow grim wl-clipboard wtype xdg-utils
if [[ ${1:-} == --with-overlay ]]; then
    sudo pacman -S --needed python-gobject python-cairo gtk3 gtk-layer-shell
fi
sudo install -Dm644 70-skydive-uinput.rules /etc/udev/rules.d/70-skydive-uinput.rules
echo uinput | sudo tee /etc/modules-load.d/skydive-uinput.conf >/dev/null
sudo udevadm control --reload-rules
sudo modprobe uinput
sudo udevadm trigger --action=add --subsystem-match=misc --sysname-match=uinput
sudo udevadm settle
install -Dm755 wayland_overlay.py "$HOME/.local/lib/skydive/wayland_overlay.py"
install -Dm755 niri_agent.py "$HOME/.local/lib/skydive/niri_agent.py"
install -Dm644 skydive-niri.service "$HOME/.config/systemd/user/skydive-niri.service"
umask 077
mkdir -p "$HOME/.config/skydive"
config="$HOME/.config/skydive/remote.env"
if [[ ! -e "$config" ]]; then
    python -c 'import secrets; print("SKYDIVE_REMOTE_TOKEN="+secrets.token_hex(32))' > "$config"
fi
chmod 600 "$config"
if [[ -n ${NIRI_SOCKET:-} && -n ${WAYLAND_DISPLAY:-} ]]; then
    systemctl --user import-environment NIRI_SOCKET WAYLAND_DISPLAY XDG_RUNTIME_DIR
fi
systemctl --user daemon-reload
systemctl --user enable skydive-niri.service
if [[ -w /dev/uinput ]] && systemctl --user is-active --quiet graphical-session.target; then
    for key in NIRI_SOCKET WAYLAND_DISPLAY XDG_RUNTIME_DIR; do
        if ! systemctl --user show-environment | grep "^$key=." >/dev/null; then
            echo "Missing $key in user manager. Import the Niri session environment first." >&2
            exit 1
        fi
    done
    systemctl --user restart skydive-niri.service
else
    echo 'Enabled for the next active Niri session. Check /dev/uinput access after login.'
fi
echo 'Token file: ~/.config/skydive/remote.env (keep private)'
