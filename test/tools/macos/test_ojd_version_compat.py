"""验证 OJD 0.7.1 安装源、版本匹配（含 +build 后缀）及 0.6.0-alpha.1 兼容。"""

from __future__ import annotations

import plistlib
import subprocess
from pathlib import Path

import pytest

from one_dragon.base.controller.macos import ojd_service
from one_dragon.base.controller.macos.ojd_gamepad_client import OjdGamepadClient


def test_ojd_service_points_to_gitlab_0_7_1() -> None:
    """默认安装版本指向 GitLab 0.7.1 官方发布包。"""
    assert ojd_service.OJD_VERSION == '0.7.1'
    assert ojd_service.OJD_DOWNLOAD_URL == (
        'https://gitlab.com/xte/openjoystickdriver/OpenJoystickDriver/-/releases/'
        '0.7.1/downloads/OpenJoystickDriver-0.7.1-macOS.dmg'
    )
    assert '0.7.1' in ojd_service.SUPPORTED_OJD_VERSIONS
    assert '0.6.0-alpha.1' in ojd_service.SUPPORTED_OJD_VERSIONS


@pytest.mark.parametrize(
    ('bundle_version', 'accepted'),
    [
        ('0.7.1', True),
        ('0.6.0-alpha.1', True),
        ('0.7.0', False),
        ('0.7.10', False),
    ],
)
def test_verify_ojd_app_accepts_supported_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bundle_version: str,
    accepted: bool,
) -> None:
    """应用校验同时接受 0.7.1 与已有 0.6.0-alpha.1，拒绝未核验版本。"""
    app = tmp_path / 'OpenJoystickDriver.app'
    contents = app / 'Contents'
    contents.mkdir(parents=True)
    (contents / 'Info.plist').write_bytes(plistlib.dumps({
        'CFBundleIdentifier': 'com.openjoystickdriver',
        'CFBundleShortVersionString': bundle_version,
    }))

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        output = plistlib.dumps({'com.apple.developer.hid.virtual.device': True}) if command[:2] == ['codesign', '-d'] else b''
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr=b'')

    monkeypatch.setattr(ojd_service.subprocess, 'run', fake_run)
    if accepted:
        ojd_service.verify_ojd_app(app)
    else:
        with pytest.raises(ValueError, match='只支持官方 OJD'):
            ojd_service.verify_ojd_app(app)


@pytest.mark.parametrize(
    ('raw_version', 'expected'),
    [
        ('0.7.1', '0.7.1'),
        ('0.7.1+build.1.41.29.sha.4b46cc9562af (1.41.29)\n', '0.7.1'),
        ('0.7.1+build.1.41.29.sha.4b46cc9562af', '0.7.1'),
        ('0.6.0-alpha.1', '0.6.0-alpha.1'),
        ('0.7.10', None),
        ('0.7.1-alpha.1', None),
        ('0.7.0', None),
        (None, None),
    ],
)
def test_client_version_matching_handles_build_metadata(
    raw_version: object, expected: str | None,
) -> None:
    """兼容 0.7.1 的 SemVer +build 元数据输出，不误放行其他版本。"""
    assert OjdGamepadClient._match_supported_version(raw_version) == expected
