"""
插件注册表 - 负责第三方算子的发现、加载、注册与卸载

插件打包规范（plugin.json 示例）：
{
    "plugin_id": "my-nlp-operators",
    "version": "1.0.0",
    "author": "community-dev",
    "description": "中文 NLP 专用算子集",
    "min_framework_version": "1.0.0",
    "operators": [
        {
            "name": "chinese_word_segmentation",
            "class": "my_plugin.operators.nlp.ChineseWordSegmentationOperation",
            "category": "mapping",
            "description": "基于 jieba 的中文分词算子"
        }
    ]
}

安装方式：
    registry = PluginRegistry()
    registry.install_from_path("./my_plugin/")
    registry.install_from_pypi("my-nlp-operators")
    registry.auto_discover()          # 扫描 ~/.mdp/plugins/ 等标准路径

entry_points 声明（setup.py / pyproject.toml）：
    entry_points={"mdp.operators": ["op_name = my_module:MyOpClass"]}
"""

import importlib
import json
import logging
import sys
from datetime import datetime

logger = logging.getLogger(__name__)
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class OperatorPluginInfo(BaseModel):
    """已安装插件的元数据。"""
    plugin_id: str
    version: str
    author: str = "unknown"
    description: str = ""
    install_path: str = ""
    installed_at: datetime = Field(default_factory=datetime.now)
    operators: List[Dict[str, Any]] = Field(default_factory=list)
    status: str = "active"  # active | disabled | error


class PluginRegistry:
    """插件注册表。

    插件查找路径（按优先级）：
      1. 用户通过构造函数传入的 plugin_dirs
      2. ~/.mdp/plugins/
      3. 当前工作目录下的 .mdp_plugins/
      4. 已安装 Python 包中声明了 mdp.operators entry_points 的包

    所有算子最终通过 OperationRegistry.register() 注册，对 Pipeline 透明。
    """

    REGISTRY_FILE = ".cache/installed_plugins.json"
    DEFAULT_SCAN_DIRS = [
        str(Path.home() / ".mdp" / "plugins"),
        ".mdp_plugins",
    ]

    def __init__(self, plugin_dirs: Optional[List[str]] = None):
        self._extra_dirs: List[str] = plugin_dirs or []
        self._installed: Dict[str, OperatorPluginInfo] = {}
        self._load_registry()

    # ── 安装 ──────────────────────────────────────────────────────────────────

    def install_from_path(self, plugin_path: str) -> OperatorPluginInfo:
        """从本地目录安装插件。

        工作流：
          1. 读取 plugin.json
          2. 将插件目录加入 sys.path
          3. 逐个 import 算子类并注册到 OperationRegistry
          4. 持久化安装记录
        """
        path = Path(plugin_path).resolve()
        plugin_json = path / "plugin.json"
        if not plugin_json.exists():
            raise FileNotFoundError(f"plugin.json not found in {plugin_path}")

        with open(plugin_json, encoding="utf-8") as f:
            meta = json.load(f)

        self._check_framework_version(meta.get("min_framework_version"))

        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

        loaded = self._load_operator_classes(meta.get("operators", []))

        info = OperatorPluginInfo(
            plugin_id=meta["plugin_id"],
            version=meta.get("version", "0.0.0"),
            author=meta.get("author", "unknown"),
            description=meta.get("description", ""),
            install_path=str(path),
            operators=loaded,
        )
        self._installed[info.plugin_id] = info
        self._save_registry()
        logger.info("[PluginRegistry] Installed plugin '%s' (%s operators)", info.plugin_id, len(loaded))
        return info

    def install_from_pypi(
        self, package_name: str, version: Optional[str] = None
    ) -> OperatorPluginInfo:
        """从 PyPI 安装插件包，然后通过 entry_points 发现算子。"""
        import subprocess

        pkg_spec = f"{package_name}=={version}" if version else package_name
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg_spec, "--quiet"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"pip install failed for '{pkg_spec}':\n{result.stderr}"
            )
        return self._load_from_entry_points(package_name)

    # ── 自动发现 ──────────────────────────────────────────────────────────────

    def auto_discover(self) -> int:
        """扫描所有标准插件目录并自动安装找到的插件。返回加载的插件数量。"""
        search_dirs = self._extra_dirs + self.DEFAULT_SCAN_DIRS
        loaded_count = 0

        for dir_path in search_dirs:
            p = Path(dir_path)
            if not p.exists():
                continue
            for plugin_dir in p.iterdir():
                if plugin_dir.is_dir() and (plugin_dir / "plugin.json").exists():
                    if plugin_dir.name in self._installed:
                        continue  # 已安装，跳过
                    try:
                        self.install_from_path(str(plugin_dir))
                        loaded_count += 1
                    except Exception as e:
                        logger.error("[PluginRegistry] Failed to load %s: %s", plugin_dir.name, e)

        # 同时扫描 Python entry_points
        loaded_count += self._discover_from_entry_points()
        return loaded_count

    # ── 卸载 ──────────────────────────────────────────────────────────────────

    def uninstall(self, plugin_id: str) -> None:
        """从 OperationRegistry 移除算子，并删除安装记录。"""
        if plugin_id not in self._installed:
            raise KeyError(f"Plugin '{plugin_id}' is not installed")

        from ..core.pipeline import OperationRegistry

        info = self._installed.pop(plugin_id)
        for op in info.operators:
            OperationRegistry._operations.pop(op.get("name", ""), None)

        self._save_registry()
        logger.info("[PluginRegistry] Uninstalled plugin '%s'", plugin_id)

    # ── 查询 ──────────────────────────────────────────────────────────────────

    def list_installed(self) -> List[OperatorPluginInfo]:
        """列出所有已安装插件。"""
        return list(self._installed.values())

    def get_plugin(self, plugin_id: str) -> Optional[OperatorPluginInfo]:
        return self._installed.get(plugin_id)

    # ── 内部实现 ──────────────────────────────────────────────────────────────

    def _load_operator_classes(
        self, operator_defs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """导入算子类并注册到 OperationRegistry，返回成功加载的定义列表。"""
        from ..core.pipeline import OperationRegistry

        loaded = []
        for op_def in operator_defs:
            name = op_def.get("name", "")
            class_path = op_def.get("class", "")
            if not name or not class_path:
                continue
            try:
                module_path, class_name = class_path.rsplit(".", 1)
                module = importlib.import_module(module_path)
                op_class = getattr(module, class_name)
                OperationRegistry.register(name, op_class)
                loaded.append(op_def)
                logger.debug("[PluginRegistry] Registered operator: %s", name)
            except Exception as e:
                logger.warning("[PluginRegistry] Failed to load '%s': %s", name, e)
        return loaded

    def _load_from_entry_points(self, package_name: str) -> OperatorPluginInfo:
        """通过 Python entry_points 机制发现并注册算子。"""
        from ..core.pipeline import OperationRegistry

        try:
            from importlib.metadata import entry_points
            eps = entry_points(group="mdp.operators")
        except Exception:
            eps = []

        loaded = []
        for ep in eps:
            try:
                op_class = ep.load()
                OperationRegistry.register(ep.name, op_class)
                loaded.append({"name": ep.name, "class": f"{op_class.__module__}.{op_class.__name__}"})
                logger.debug("[PluginRegistry] Registered via entry_points: %s", ep.name)
            except Exception as e:
                logger.warning("[PluginRegistry] Failed to load entry_point '%s': %s", ep.name, e)

        info = OperatorPluginInfo(
            plugin_id=package_name,
            version="unknown",
            description=f"Loaded via entry_points: {package_name}",
            operators=loaded,
        )
        if loaded:
            self._installed[package_name] = info
            self._save_registry()
        return info

    def _discover_from_entry_points(self) -> int:
        """全局扫描所有 mdp.operators entry_points，返回新注册的算子数。"""
        try:
            from importlib.metadata import entry_points
            eps = list(entry_points(group="mdp.operators"))
        except Exception:
            return 0

        from ..core.pipeline import OperationRegistry

        count = 0
        for ep in eps:
            if ep.name in OperationRegistry._operations:
                continue  # 已注册
            try:
                op_class = ep.load()
                OperationRegistry.register(ep.name, op_class)
                count += 1
            except Exception:
                pass
        return count

    @staticmethod
    def _check_framework_version(min_version: Optional[str]) -> None:
        """检查框架版本是否满足插件最低要求。"""
        if not min_version:
            return
        try:
            from packaging.version import Version
            import multimodal_data_processor
            fw_version = getattr(multimodal_data_processor, "__version__", "0.0.0")
            if Version(fw_version) < Version(min_version):
                raise RuntimeError(
                    f"Plugin requires framework version >= {min_version}, "
                    f"but current version is {fw_version}"
                )
        except ImportError:
            pass  # packaging 未安装时跳过版本检查

    def _load_registry(self) -> None:
        """从磁盘加载已安装插件记录。"""
        registry_path = Path(self.REGISTRY_FILE)
        if not registry_path.exists():
            return
        try:
            with open(registry_path, encoding="utf-8") as f:
                data = json.load(f)
            for plugin_id, info_dict in data.items():
                try:
                    self._installed[plugin_id] = OperatorPluginInfo(**info_dict)
                except Exception as e:
                    logger.warning("[PluginRegistry] Warning: Failed to load entry '%s': %s", plugin_id, e)
        except Exception as e:
            logger.warning("[PluginRegistry] Warning: Failed to load registry file: %s", e)

    def _save_registry(self) -> None:
        """将已安装插件记录持久化到磁盘。"""
        path = Path(self.REGISTRY_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {pid: info.model_dump(mode="json") for pid, info in self._installed.items()},
                f, indent=2, default=str, ensure_ascii=False,
            )
