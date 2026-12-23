# Open the Raspberry Pi desktop in this PC's browser (view and control).
# ASCII only on purpose: Windows PowerShell 5.1 misreads UTF-8 without BOM.
# Uses SSH key login; no password is stored here.
param([string]$PiHost = 'rpi4-assembly.local')

# resize=scale fits the whole Pi desktop into the browser window (resize=off cropped it on a Windows 125% DPI display, 2026-12-03); quality 0-9 is the JPEG quality.
$url = 'http://127.0.0.1:6080/vnc.html?autoconnect=true&resize=scale&quality=9&compression=2'
# HostKeyAlias keeps strict host key checking when the hotspot gives the Pi a new IP.
$ssh = @('-4', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'HostKeyAlias=192.168.34.20')

# Wi-Fi power saving causes lag spikes; turn it off on every connect (reverts on Pi reboot).
# A failure only prints a warning and does not block the desktop connection.
$remote = 'sudo -n /usr/sbin/iw dev wlan0 set power_save off || echo "WARNING: could not disable Wi-Fi power save"; ' +
    '/usr/sbin/iw dev wlan0 get power_save; ' +
    'export XDG_RUNTIME_DIR=/run/user/$(id -u); ' +
    'systemctl --user is-active -q pc-wayvnc || { systemctl --user reset-failed pc-wayvnc 2>/dev/null; ' +
    'systemd-run -q --user --unit=pc-wayvnc --setenv=WAYLAND_DISPLAY=wayland-0 --setenv=XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR /usr/bin/wayvnc -C /dev/null 127.0.0.1 5900; }; ' +
    'systemctl --user is-active -q pc-novnc || { systemctl --user reset-failed pc-novnc 2>/dev/null; ' +
    'systemd-run -q --user --unit=pc-novnc /usr/bin/websockify --web=/usr/share/novnc 127.0.0.1:6080 127.0.0.1:5900; }; ' +
    'sleep 2; systemctl --user is-active pc-wayvnc pc-novnc'

function Test-PiPage {
    try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 4 'http://127.0.0.1:6080/vnc.html').StatusCode -eq 200 }
    catch { $false }
}

Write-Host "Connecting to $PiHost ..."
& ssh @ssh "pi@$PiHost" $remote
if ($LASTEXITCODE -ne 0) {
    Write-Host 'FAILED. Check: Pi powered on, same hotspot, desktop logged in.'
    Write-Host 'If the name does not resolve, run again with the IP: -PiHost 192.168.x.x'
    exit 1
}

if (-not (Test-PiPage)) {
    $busy = Get-NetTCPConnection -LocalPort 6080 -State Listen -ErrorAction SilentlyContinue
    if ($busy) {
        Write-Host 'FAILED. Local port 6080 is busy but not serving the Pi page. Close the old tunnel window.'
        exit 1
    }
    $tunnel = $ssh + @('-N', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=15',
        '-L', '127.0.0.1:6080:127.0.0.1:6080', "pi@$PiHost")
    Start-Process ssh -ArgumentList $tunnel -WindowStyle Minimized
    $ready = $false
    foreach ($i in 1..10) { Start-Sleep -Seconds 1; if (Test-PiPage) { $ready = $true; break } }
    if (-not $ready) { Write-Host 'FAILED. Tunnel did not come up.'; exit 1 }
}

Start-Process $url
Write-Host "OK: $url"
Write-Host 'Keep the minimized ssh window open. Close it to disconnect.'
exit 0
