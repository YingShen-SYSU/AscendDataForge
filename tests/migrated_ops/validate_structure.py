"""
验证迁移算子的基本结构和参数（不依赖外部库）
"""
import sys
import os
import ast

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def parse_operation_file(filepath):
    """解析操作文件，提取关键信息"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    try:
        tree = ast.parse(content)
    except SyntaxError as e:
        return {"error": f"语法错误: {e}"}
    
    result = {
        "class_name": None,
        "operation_type": None,
        "has_params_schema": False,
        "params_schema_keys": [],
        "has_execute": False,
        "has_filter": False,
        "base_classes": []
    }
    
    for node in ast.walk(tree):
        # 查找类定义
        if isinstance(node, ast.ClassDef):
            # 跳过stub类（以下划线开头）
            if node.name.startswith('_'):
                continue
            
            result["class_name"] = node.name
            result["class_name"] = node.name
            # 获取基类
            for base in node.bases:
                if isinstance(base, ast.Name):
                    result["base_classes"].append(base.id)
                elif isinstance(base, ast.Attribute):
                    result["base_classes"].append(base.attr)
            
            # 查找类属性和方法
            for item in node.body:
                # 检查 operation_type
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name) and target.id == "operation_type":
                            if isinstance(item.value, ast.Attribute):
                                result["operation_type"] = item.value.attr
                
                # 检查 PARAMS_SCHEMA
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name) and target.id == "PARAMS_SCHEMA":
                            result["has_params_schema"] = True
                            # 尝试提取参数键
                            if isinstance(item.value, ast.Dict):
                                for key in item.value.keys:
                                    if isinstance(key, ast.Constant):
                                        result["params_schema_keys"].append(key.value)
                
                # 检查方法
                if isinstance(item, ast.FunctionDef):
                    if item.name == "execute":
                        result["has_execute"] = True
                    if item.name == "filter":
                        result["has_filter"] = True
    
    return result


def validate_all_operations():
    """验证所有迁移的操作"""
    print("=" * 70)
    print("迁移算子结构验证（静态分析）")
    print("=" * 70)
    
    base_path = "multimodal_data_processor/operations"
    
    operations = {
        "filtering": [
            "bleu_sample_filter_operation.py",
            "blocklist_filter_operation.py",
            "cider_sample_filter_operation.py",
            "mean_word_length_filter_operation.py",
            "ngram_sample_filter_operation.py",
            "special_char_filter_operation.py",
            "image_aspect_ratio_filter_operation.py",
            "image_nsfw_filter_operation.py",
            "image_size_filter_operation.py",
        ],
        "augmentation": [
            "random_noun_operation.py",
            "remove_repetitions_punctuation_operation.py",
            "remove_stopwords_operation.py",
            "spelling_correction_operation.py",
            "stemming_lemmatization_operation.py",
            "text_normalization_operation.py",
            "image_canny_operation.py",
            "image_captioning_operation.py",
            "image_random_crop_operation.py",
            "image_random_flip_operation.py",
            "video_resize_aspect_ratio_operation.py",
        ]
    }
    
    total = 0
    passed = 0
    errors = []
    
    for module, files in operations.items():
        print(f"\n📁 {module.upper()} 模块:")
        print("-" * 70)
        
        for filename in files:
            total += 1
            filepath = os.path.join(base_path, module, filename)
            
            if not os.path.exists(filepath):
                print(f"  ✗ {filename} - 文件不存在")
                errors.append(f"{filename}: 文件不存在")
                continue
            
            result = parse_operation_file(filepath)
            
            if "error" in result:
                print(f"  ✗ {filename} - {result['error']}")
                errors.append(f"{filename}: {result['error']}")
                continue
            
            # 验证规则
            checks = []
            
            # 1. 类名应该以 Operation 结尾
            if result["class_name"] and result["class_name"].endswith("Operation"):
                checks.append("类名正确")
            else:
                checks.append(f"类名错误: {result['class_name']}")
            
            # 2. 应该设置 operation_type
            if result["operation_type"]:
                checks.append(f"operation_type={result['operation_type']}")
            else:
                checks.append("缺少operation_type")
            
            # 3. 应该有 PARAMS_SCHEMA
            if result["has_params_schema"]:
                checks.append("有PARAMS_SCHEMA")
            else:
                checks.append("缺少PARAMS_SCHEMA")
            
            # 4. 应该有 execute 方法
            if result["has_execute"]:
                checks.append("有execute方法")
            else:
                checks.append("缺少execute方法")
            
            # 5. FilteringOperation 应该有 filter 方法
            if "FilteringOperation" in result["base_classes"]:
                if result["has_filter"]:
                    checks.append("有filter方法")
                else:
                    checks.append("缺少filter方法")
            
            # 检查是否所有关键项都通过
            all_passed = all(not c.startswith("缺少") and not c.startswith("类名错误") for c in checks)
            
            if all_passed:
                print(f"  ✓ {result['class_name']}")
                print(f"    {', '.join(checks)}")
                passed += 1
            else:
                print(f"  ✗ {result['class_name']}")
                print(f"    {', '.join(checks)}")
                errors.append(f"{filename}: {'; '.join(checks)}")
    
    print("\n" + "=" * 70)
    print(f"验证结果: {passed}/{total} 个算子通过验证")
    print("=" * 70)
    
    if errors:
        print("\n❌ 错误详情:")
        for err in errors:
            print(f"  - {err}")
    else:
        print("\n🎉 所有算子结构验证通过!")
    
    return passed == total


def check_pipeline_registration():
    """检查Pipeline注册"""
    print("\n" + "=" * 70)
    print("Pipeline注册检查")
    print("=" * 70)
    
    pipeline_file = "multimodal_data_processor/core/pipeline.py"
    
    if not os.path.exists(pipeline_file):
        print(f"  ✗ Pipeline文件不存在: {pipeline_file}")
        return False
    
    with open(pipeline_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查导入语句
    filtering_imports = [
        "BleuSampleFilterOperation",
        "BlocklistFilterOperation",
        "CiderSampleFilterOperation",
        "MeanWordLengthFilterOperation",
        "NgramSampleFilterOperation",
        "SpecialCharFilterOperation",
        "ImageAspectRatioFilterOperation",
        "ImageNsfwFilterOperation",
        "ImageSizeFilterOperation",
    ]
    
    augmentation_imports = [
        "RandomNounAugmentationOperation",
        "RemoveRepetitionsPunctuationOperation",
        "RemoveStopwordsOperation",
        "SpellingCorrectionOperation",
        "StemmingLemmatizationOperation",
        "TextNormalizationOperation",
        "ImageCannyAugmentationOperation",
        "ImageCaptioningOperation",
        "ImageRandomCropOperation",
        "ImageRandomFlipOperation",
        "VideoResizeAspectRatioOperation",
    ]
    
    registered_ops = [
        "'bleu_sample_filter'",
        "'blocklist_filter'",
        "'cider_sample_filter'",
        "'mean_word_length_filter'",
        "'ngram_sample_filter'",
        "'special_char_filter'",
        "'image_aspect_ratio_filter'",
        "'image_nsfw_filter'",
        "'image_size_filter'",
        "'random_noun'",
        "'remove_repetitions_punctuation'",
        "'remove_stopwords'",
        "'spelling_correction'",
        "'stemming_lemmatization'",
        "'text_normalization'",
        "'image_canny'",
        "'image_captioning'",
        "'image_random_crop'",
        "'image_random_flip'",
        "'video_resize_aspect_ratio'",
    ]
    
    print("\n  导入检查:")
    all_imports = filtering_imports + augmentation_imports
    missing_imports = [op for op in all_imports if op not in content]
    
    if missing_imports:
        print(f"    ✗ 缺少 {len(missing_imports)} 个导入")
        for op in missing_imports[:5]:
            print(f"      - {op}")
        if len(missing_imports) > 5:
            print(f"      ... 还有 {len(missing_imports) - 5} 个")
    else:
        print(f"    ✓ 所有 {len(all_imports)} 个操作类已导入")
    
    print("\n  注册检查:")
    missing_regs = [op for op in registered_ops if op not in content]
    
    if missing_regs:
        print(f"    ✗ 缺少 {len(missing_regs)} 个注册")
        for op in missing_regs[:5]:
            print(f"      - {op}")
        if len(missing_regs) > 5:
            print(f"      ... 还有 {len(missing_regs) - 5} 个")
    else:
        print(f"    ✓ 所有 {len(registered_ops)} 个操作已注册到Pipeline")
    
    return len(missing_imports) == 0 and len(missing_regs) == 0


def check_init_exports():
    """检查__init__.py导出"""
    print("\n" + "=" * 70)
    print("__init__.py 导出检查")
    print("=" * 70)
    
    modules = ["filtering", "augmentation"]
    all_ok = True
    
    for module in modules:
        init_file = f"multimodal_data_processor/operations/{module}/__init__.py"
        
        if not os.path.exists(init_file):
            print(f"\n  ✗ {init_file} 不存在")
            all_ok = False
            continue
        
        with open(init_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查是否有__all__
        has_all = "__all__" in content
        has_from_imports = "from ." in content
        
        if has_all and has_from_imports:
            print(f"\n  ✓ {module}/__init__.py 导出正确")
        else:
            print(f"\n  ✗ {module}/__init__.py 导出不正确")
            if not has_all:
                print("    - 缺少 __all__ 定义")
            if not has_from_imports:
                print("    - 缺少 from . imports")
            all_ok = False
    
    return all_ok


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("迁移算子验证测试（不依赖外部库）")
    print("=" * 70)
    
    results = []
    
    # 测试1: 操作结构
    results.append(("操作结构验证", validate_all_operations()))
    
    # 测试2: Pipeline注册
    results.append(("Pipeline注册检查", check_pipeline_registration()))
    
    # 测试3: __init__.py导出
    results.append(("__init__.py导出检查", check_init_exports()))
    
    # 总结
    print("\n" + "=" * 70)
    print("验证总结")
    print("=" * 70)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {status} - {name}")
    
    all_passed = all(r[1] for r in results)
    
    if all_passed:
        print("\n🎉 所有验证测试通过!")
        sys.exit(0)
    else:
        print("\n⚠️  部分验证测试未通过，请检查错误信息")
        sys.exit(1)
