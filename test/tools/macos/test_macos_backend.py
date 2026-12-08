"""验证后端 Mac 最小入口不依赖 Windows 剪贴板或桌面焦点。"""

import asyncio
import sys
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from one_dragon.base.operation.operation_base import OperationResult
from zzz_od.backend import backend_context as backend_module


def test_macos_keys_and_text_do_not_use_desktop_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mac 只调用手柄控制器，非法输入和文本输入不产生动作。"""
    monkeypatch.setattr(backend_module, 'sys', SimpleNamespace(platform='darwin'))
    controller = Mock(spec=['is_game_window_ready', 'btn_tap', 'btn_press'])
    controller.is_game_window_ready = True
    backend = backend_module.ZzzBackendContext(
        SimpleNamespace(ready_for_application=True, controller=controller),
    )

    assert backend.key_tap('xbox_a') == '已按下 xbox_a'
    assert backend.key_tap('xbox_ls_up', 0.1) == '已长按 xbox_ls_up(press_time=0.1s)'
    for duration in (-1, float('inf'), float('nan')):
        with pytest.raises(ValueError, match='非负秒数'):
            backend.key_tap('xbox_a', duration)
    with pytest.raises(ValueError, match='不支持的手柄按键'):
        backend.key_tap('w')
    with pytest.raises(NotImplementedError, match='暂不支持文本输入'):
        backend.input_text('示例文本', use_clipboard=True)

    controller.btn_tap.assert_called_once_with('xbox_a')
    controller.btn_press.assert_called_once_with('xbox_ls_up', press_time=0.1)


def test_macos_window_query_only_reads_bound_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """窗口状态来自已有采集窗口，未知位置保留 None。"""
    monkeypatch.setattr(backend_module, 'sys', SimpleNamespace(platform='darwin'))
    capture = SimpleNamespace(window=SimpleNamespace(title='绝区零', width=1920, height=1136))
    controller = SimpleNamespace(window_capture=capture, is_game_window_ready=True)
    backend = backend_module.ZzzBackendContext(
        SimpleNamespace(ready_for_application=True, controller=controller),
    )

    status = backend.check_window()

    assert status.win_title == '绝区零'
    assert status.is_win_valid is True
    assert (status.x, status.y, status.width, status.height) == (None, None, 1920, 1136)
    assert status.is_win_active is False
    assert status.is_win_scale is False
    capture.window = None
    with pytest.raises(backend_module.BackendNotReadyError, match='未初始化'):
        backend.check_window()


def test_windows_keys_and_text_keep_existing_input_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows 保留激活、按键控制器、逐键与剪贴板输入路径。"""
    monkeypatch.setattr(backend_module, 'sys', SimpleNamespace(platform='win32'))
    clipboard = Mock()
    monkeypatch.setitem(sys.modules, 'one_dragon.base.controller.pc_clipboard',
                        SimpleNamespace(PcClipboard=clipboard))
    controller = Mock(is_game_window_ready=True)
    backend = backend_module.ZzzBackendContext(
        SimpleNamespace(ready_for_application=True, controller=controller),
    )

    backend.key_tap('f')
    backend.key_tap('w', 0.1)
    assert backend.input_text('示例', use_clipboard=False).method == 'keyboard'
    assert backend.input_text('示例', use_clipboard=True).method == 'clipboard'

    assert controller.active_window.call_count == 4
    controller.btn_tap.assert_called_once_with('f')
    controller.btn_controller.press.assert_called_once_with('w', press_time=0.1)
    controller.input_str.assert_called_once_with('示例')
    clipboard.copy_and_paste.assert_called_once_with('示例')


@pytest.mark.parametrize('platform', ['darwin', 'win32'])
def test_desktop_api_is_only_registered_on_windows(
    monkeypatch: pytest.MonkeyPatch, platform: str,
) -> None:
    """Mac 可观察窗口和使用手柄按键；桌面工具与关闭路由仍为 Windows 专用。"""
    from zzz_od.backend.http import routes
    from zzz_od.backend.mcp import app

    stub_sys = SimpleNamespace(platform=platform)
    monkeypatch.setattr(app, 'sys', stub_sys)
    monkeypatch.setattr(routes, 'sys', stub_sys)
    backend = Mock()
    server = app.create_mcp_server(backend)
    routes.register_http_routes(server, backend)

    tools = server._tool_manager._tools.keys()
    desktop = {'goto_screen', 'click_game', 'drag', 'input_text', 'close_game'}
    assert {'check_game_window', 'key_tap', 'run_one_dragon'} <= tools
    assert desktop & tools == (desktop if platform == 'win32' else set())
    paths = {route.path for route in server.streamable_http_app().routes}
    assert {'/game/window', '/game/status'} <= paths
    assert ('/game/close' in paths) == (platform == 'win32')


def test_macos_backend_prepares_existing_gamepad_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """两种后端入口都派发现有 Mac 准备流程，不调用 Windows 启动。"""
    from zzz_od.backend.http import routes
    from zzz_od.backend.mcp import app
    from zzz_od.operation.enter_game import game_session_entry
    from zzz_od.operation.enter_game.mac_bootstrap_game_session import (
        MacBootstrapGameSession,
    )

    mac = SimpleNamespace(platform='darwin')
    monkeypatch.setattr(app, 'sys', mac)
    monkeypatch.setattr(game_session_entry, 'sys', mac)
    future: Future[OperationResult] = Future()
    future.set_result(OperationResult(success=True))
    backend = Mock()
    backend.start_run.return_value = (True, future)
    tool = app.make_open_game(backend)

    with pytest.raises(NotImplementedError, match='仅 Windows'):
        asyncio.run(tool(enter=False))
    backend.start_run.assert_not_called()
    assert asyncio.run(tool()).success
    assert asyncio.run(routes.handle_game_enter(backend)).status_code == 200
    factories = {call.args[0]: call.args[1] for call in backend.start_run.call_args_list}
    assert factories.keys() == {'mcp', 'http'}
    assert all(isinstance(factory(Mock()), MacBootstrapGameSession) for factory in factories.values())
