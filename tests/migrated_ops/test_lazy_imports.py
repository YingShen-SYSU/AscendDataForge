"""
测试公共按需加载模块
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def test_lazy_imports():
    """测试按需加载模块"""
    print("=" * 60)
    print("测试公共按需加载模块")
    print("=" * 60)
    
    # 测试1: 导入模块
    print("\n1. 测试模块导入:")
    try:
        from multimodal_data_processor.utils import get_nlp_backend, ensure_nltk, ensure_jieba
        print("  ✓ 成功导入公共方法")
    except Exception as e:
        print(f"  ✗ 导入失败: {e}")
        return False
    
    # 测试2: 获取NLP后端
    print("\n2. 测试获取NLP后端:")
    try:
        nlp = get_nlp_backend()
        print(f"  ✓ 成功获取NLP后端实例")
        print(f"    单例验证: {nlp is get_nlp_backend()}")
    except Exception as e:
        print(f"  ✗ 获取失败: {e}")
        return False
    
    # 测试3: 测试ensure_nltk（不依赖nltk是否安装）
    print("\n3. 测试ensure_nltk:")
    try:
        result = nlp.ensure_nltk()
        print(f"  ✓ ensure_nltk() 返回: {result}")
        if result:
            print("    nltk已安装")
        else:
            print("    nltk未安装，将使用降级方案")
    except Exception as e:
        print(f"  ✗ 调用失败: {e}")
        return False
    
    # 测试4: 测试ensure_jieba（不依赖jieba是否安装）
    print("\n4. 测试ensure_jieba:")
    try:
        result = nlp.ensure_jieba()
        print(f"  ✓ ensure_jieba() 返回: {result}")
        if result:
            print("    jieba已安装")
        else:
            print("    jieba未安装，将使用降级方案")
    except Exception as e:
        print(f"  ✗ 调用失败: {e}")
        return False
    
    # 测试5: 验证算子使用公共方法
    print("\n5. 验证算子使用公共方法:")
    try:
        from multimodal_data_processor.operations.filtering import BleuSampleFilterOperation
        from multimodal_data_processor.operations.filtering import MeanWordLengthFilterOperation
        from multimodal_data_processor.operations.augmentation import RandomNounAugmentationOperation
        
        # 检查代码中是否导入了公共方法
        import inspect
        
        bleu_source = inspect.getsource(BleuSampleFilterOperation)
        mean_source = inspect.getsource(MeanWordLengthFilterOperation)
        random_noun_source = inspect.getsource(RandomNounAugmentationOperation)
        
        checks = []
        if 'from ...utils.lazy_imports import' in bleu_source:
            checks.append("BleuSampleFilterOperation ✓")
        if 'from ...utils.lazy_imports import' in mean_source:
            checks.append("MeanWordLengthFilterOperation ✓")
        if 'from ...utils.lazy_imports import' in random_noun_source:
            checks.append("RandomNounAugmentationOperation ✓")
        
        if checks:
            print("  ✓ 以下算子已使用公共按需加载方法:")
            for check in checks:
                print(f"    - {check}")
        else:
            print("  ✗ 算子未使用公共方法")
            return False
            
    except Exception as e:
        print(f"  ✗ 验证失败: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
    return True


def test_no_module_level_import():
    """测试模块级别没有nltk/jieba导入"""
    print("\n" + "=" * 60)
    print("测试模块级别导入清理")
    print("=" * 60)
    
    files_to_check = [
        "multimodal_data_processor/operations/filtering/bleu_sample_filter_operation.py",
        "multimodal_data_processor/operations/filtering/cider_sample_filter_operation.py",
        "multimodal_data_processor/operations/filtering/mean_word_length_filter_operation.py",
        "multimodal_data_processor/operations/filtering/ngram_sample_filter_operation.py",
        "multimodal_data_processor/operations/augmentation/random_noun_operation.py",
        "multimodal_data_processor/operations/augmentation/remove_stopwords_operation.py",
        "multimodal_data_processor/operations/augmentation/stemming_lemmatization_operation.py",
    ]
    
    all_passed = True
    
    for filepath in files_to_check:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # 检查是否还有模块级别的nltk/jieba导入
        lines = content.split('\n')
        has_module_import = False
        
        for i, line in enumerate(lines[:30]):  # 检查前30行
            stripped = line.strip()
            if stripped.startswith('import nltk') or stripped.startswith('import jieba'):
                # 排除在方法内部的导入（通过缩进判断）
                if not line.startswith(' ') and not line.startswith('\t'):
                    has_module_import = True
                    print(f"  ✗ {filepath}: 第{i+1}行仍有模块级导入: {line.strip()}")
                    all_passed = False
                    break
        
        if not has_module_import:
            filename = os.path.basename(filepath)
            print(f"  ✓ {filename}: 无模块级nltk/jieba导入")
    
    if all_passed:
        print("\n✅ 所有文件已清理模块级导入")
    else:
        print("\n⚠️ 部分文件仍有模块级导入")
    
    return all_passed


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("公共按需加载模块测试")
    print("=" * 60 + "\n")
    
    results = []
    results.append(("公共模块功能测试", test_lazy_imports()))
    results.append(("模块级导入清理测试", test_no_module_level_import()))
    
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {status} - {name}")
    
    if all(r[1] for r in results):
        print("\n🎉 所有测试通过!")
        sys.exit(0)
    else:
        print("\n⚠️  部分测试未通过")
        sys.exit(1)
