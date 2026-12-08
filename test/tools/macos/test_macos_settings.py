"""验证设置页面隔离 Windows 功能，且不改写用户配置。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication

from one_dragon_qt.utils import gamepad_hint
from one_dragon_qt.view.setting import (
    setting_custom_interface,
    setting_env_interface,
    setting_push_interface,
)
from zzz_od.application.world_patrol.world_patrol_app_setting import (
    WorldPatrolAppSetting,
)
from zzz_od.gui.app_setting import world_patrol_combined_setting_interface
from zzz_od.gui.view.devtools import operation_debug_interface
from zzz_od.gui.view.setting import app_setting_interface


@pytest.fixture(scope='module')
def qapp() -> QApplication:
    """由测试命令使用 offscreen 平台，不打开桌面窗口。"""
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('platform', ['darwin', 'win32'])
def test_settings_pages_keep_platform_specific_navigation(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, platform: str,
) -> None:
    """Mac 保留手柄设置页，悬浮窗设置按上游合并到游戏设置。"""
    monkeypatch.setattr(app_setting_interface, 'sys', SimpleNamespace(platform=platform))

    interface = app_setting_interface.AppSettingInterface(SimpleNamespace())
    names = [interface.stacked_widget.widget(i).objectName()
             for i in range(interface.stacked_widget.count())]
    expected = ['setting_game_interface', 'setting_env_interface',
                'setting_push_interface', 'setting_custom_interface']
    if platform == 'darwin':
        expected.insert(1, 'setting_gamepad_interface')
    assert names == expected
    interface.close()


def test_macos_world_patrol_settings_only_offer_configuration(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """从正式设置入口打开，Mac 可管理配置，无法从录制页操作游戏。"""
    monkeypatch.setattr(
        world_patrol_combined_setting_interface, 'sys', SimpleNamespace(platform='darwin'),
    )
    interface = WorldPatrolAppSetting.get_setting_cls()(Mock())
    assert [page.objectName() for page in interface.sub_interfaces] == [
        'world_patrol_setting_interface', 'world_patrol_route_list_interface',
    ]
    interface.close()


def test_macos_operation_debug_cannot_check_or_queue_windows_driver(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """读取旧的后台配置也不会触发 Windows 安装入口。"""
    mac = SimpleNamespace(platform='darwin')
    monkeypatch.setattr(gamepad_hint, 'sys', mac)
    monkeypatch.setattr(operation_debug_interface, 'sys', mac)
    check_driver = Mock()
    monkeypatch.setattr(operation_debug_interface, 'check_background_mode_available', check_driver)

    interface = operation_debug_interface.OperationDebugInterface(Mock())
    top = interface.get_widget_at_top()
    interface._on_background_mode_changed(True)
    assert interface.background_mode_opt.isHidden()
    check_driver.assert_not_called()
    assert gamepad_hint.check_background_mode_available(top) is False
    parent = Mock()
    assert gamepad_hint.enqueue_vigembus_installer(parent) is None
    parent.window.assert_not_called()
    top.close()
    interface.close()


@pytest.mark.parametrize('platform', ['darwin', 'win32'])
def test_environment_settings_keep_windows_options_on_windows(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, platform: str,
) -> None:
    """平台专用控件及其配置只在 Windows 初始化，通用配置仍可读取。"""
    monkeypatch.setattr(setting_env_interface, 'sys', SimpleNamespace(platform=platform))
    env = SimpleNamespace(
        developer_mode=False, proxy_type='None', get_prop_adapter=Mock(return_value=None),
    )
    ctx = SimpleNamespace(
        env_config=env,
        repo_config=SimpleNamespace(get_source_options=lambda name: []),
        init_controller=Mock(), init_async=Mock(),
    )
    interface = setting_env_interface.SettingEnvInterface(ctx)
    interface.on_interface_shown()

    assert hasattr(interface, 'screenshot_method_opt') is (platform == 'win32')
    assert hasattr(interface, 'key_start_running_input') is (platform == 'win32')
    assert hasattr(interface, 'copy_screenshot_opt') is (platform == 'win32')
    config_keys = {call.args[0] for call in env.get_prop_adapter.call_args_list}
    windows_keys = {'screenshot_method', 'copy_screenshot', 'key_start_running',
                    'key_stop_running', 'key_screenshot', 'key_debug'}
    assert windows_keys <= config_keys if platform == 'win32' else not windows_keys & config_keys
    assert {'is_debug', 'developer_mode', 'pip_source', 'proxy_type'} <= config_keys
    ctx.init_controller.assert_not_called()
    ctx.init_async.assert_not_called()
    interface.close()


def test_banner_picker_uses_qt_pictures_directory(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """取消图片选择时不写文件，默认目录取自 Qt。"""
    picker = Mock(return_value=('', ''))
    monkeypatch.setattr(setting_custom_interface.QFileDialog, 'getOpenFileName', picker)
    interface = setting_custom_interface.SettingCustomInterface(SimpleNamespace())

    interface._on_banner_select_clicked()

    assert picker.call_args.args[2] == QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.PicturesLocation,
    )
    interface.close()


def test_notification_command_uses_qt_clipboard(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """主动复制命令使用 Qt，不访问系统剪贴板或 Windows 模块。"""
    clipboard = Mock()
    monkeypatch.setattr(setting_push_interface, 'QApplication', SimpleNamespace(
        clipboard=lambda: clipboard,
    ))
    ctx = SimpleNamespace(push_service=SimpleNamespace(
        get_channel_config=lambda name: {'URL': 'https://example.com/webhook'},
    ))
    interface = setting_push_interface.SettingPushInterface(ctx)
    interface._show_success_message = Mock()

    interface._generate_curl('unix')

    clipboard.setText.assert_called_once()
    assert 'https://example.com/webhook' in clipboard.setText.call_args.args[0]
    interface._show_success_message.assert_called_once()
    interface.close()
