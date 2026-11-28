"""
Windows 平台日志兼容工具

在 Windows 下，Python 默认使用 GBK 编码，而 Ray 的日志消息含有 emoji 字符（⚠️ ✔️ 等），
GBK 无法编码这些字符，导致 logging handler 打印 "--- Logging error ---" 噪音输出。

根本原因：Python 的 StreamHandler.emit() 内部有 try/except Exception: self.handleError()，
UnicodeEncodeError 在 emit 内部就被捕获并转给 handleError，不会向外传播。
因此正确的拦截点是 Handler.handleError，而非 StreamHandler.emit。
"""
import sys
import logging

_PATCHED = False


def patch_windows_unicode_logging() -> None:
    """
    修复 Windows GBK 编码环境下 logging 处理 Unicode 字符时的两类问题。

    **问题 1 — UnicodeEncodeError**
    Ray 日志消息含 emoji（⚠️ ✔️），GBK 无法编码。StreamHandler.emit() 在内部捕获
    写入异常后调用 self.handleError()，产生 "--- Logging error ---" 输出。
    消息本身已通过其他可用的 handler（如 Ray 的文件/控制台 handler）正常输出，不会丢失。
    修复：在 handleError 中识别 UnicodeEncodeError，直接返回而不打印错误信息。

    **问题 2 — StopIteration 泄漏**
    Ray streaming executor 结束时，后台线程的 StopIteration 可能经由
    shutdown() → logger.info() → handler.emit() 链路泄漏进 handleError，
    产生无害但令人困惑的 "--- Logging error ---"。
    修复：同样在 handleError 中识别 StopIteration 后直接返回。

    此函数在非 Windows 平台为空操作，且全局只执行一次（幂等）。
    """
    global _PATCHED
    if sys.platform != 'win32' or _PATCHED:
        return
    _PATCHED = True

    _orig_handle_error = logging.Handler.handleError

    def _safe_handle_error(self, record):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (UnicodeEncodeError, StopIteration)):
            # UnicodeEncodeError: Ray emoji 日志在 GBK 流上写入失败，消息已由其他 handler 输出
            # StopIteration:      Ray streaming executor 正常结束信号，非真实错误
            return
        _orig_handle_error(self, record)

    logging.Handler.handleError = _safe_handle_error
