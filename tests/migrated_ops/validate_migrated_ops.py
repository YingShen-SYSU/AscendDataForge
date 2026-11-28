"""
验证迁移算子的基本结构和参数
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def test_operation_structure():
    """测试所有迁移算子的基本结构"""
    print("=" * 60)
    print("开始验证迁移算子的基本结构...")
    print("=" * 60)
    
    errors = []
    success_count = 0
    
    # 测试Filtering Operations
    filtering_ops = [
        ("BleuSampleFilterOperation", "filtering"),
        ("BlocklistFilterOperation", "filtering"),
        ("CiderSampleFilterOperation", "filtering"),
        ("MeanWordLengthFilterOperation", "filtering"),
        ("NgramSampleFilterOperation", "filtering"),
        ("SpecialCharFilterOperation", "filtering"),
        ("ImageAspectRatioFilterOperation", "filtering"),
        ("ImageNsfwFilterOperation", "filtering"),
        ("ImageSizeFilterOperation", "filtering"),
    ]
    
    # 测试Augmentation Operations
    augmentation_ops = [
        ("RandomNounAugmentationOperation", "augmentation"),
        ("RemoveRepetitionsPunctuationOperation", "augmentation"),
        ("RemoveStopwordsOperation", "augmentation"),
        ("SpellingCorrectionOperation", "augmentation"),
        ("StemmingLemmatizationOperation", "augmentation"),
        ("TextNormalizationOperation", "augmentation"),
        ("ImageCannyAugmentationOperation", "augmentation"),
        ("ImageCaptioningOperation", "augmentation"),
        ("ImageRandomCropOperation", "augmentation"),
        ("ImageRandomFlipOperation", "augmentation"),
        ("VideoResizeAspectRatioOperation", "augmentation"),
    ]
    
    all_ops = filtering_ops + augmentation_ops
    
    for op_name, module in all_ops:
        try:
            if module == "filtering":
                exec(f"from multimodal_data_processor.operations.filtering import {op_name}")
            else:
                exec(f"from multimodal_data_processor.operations.augmentation import {op_name}")
            
            # 验证operation_type
            exec(f"assert {op_name}.operation_type is not None, '{op_name}没有设置operation_type'")
            
            # 验证PARAMS_SCHEMA
            exec(f"assert hasattr({op_name}, 'PARAMS_SCHEMA'), '{op_name}没有PARAMS_SCHEMA'")
            exec(f"assert 'params' in {op_name}.PARAMS_SCHEMA, '{op_name}.PARAMS_SCHEMA缺少params键'")
            
            print(f"  ✓ {op_name} - 结构验证通过")
            success_count += 1
            
        except Exception as e:
            error_msg = f"  ✗ {op_name} - 验证失败: {str(e)}"
            print(error_msg)
            errors.append(error_msg)
    
    print("\n" + "=" * 60)
    print(f"验证结果: {success_count}/{len(all_ops)} 个算子通过验证")
    print("=" * 60)
    
    if errors:
        print("\n错误详情:")
        for err in errors:
            print(err)
        return False
    
    return True


def test_pipeline_registration():
    """测试Pipeline注册"""
    print("\n" + "=" * 60)
    print("开始验证Pipeline注册...")
    print("=" * 60)
    
    try:
        from multimodal_data_processor.core.pipeline import register_default_operations
        print("  ✓ register_default_operations 导入成功")
        
        # 检查是否所有操作都已注册
        from multimodal_data_processor.core.pipeline import OperationRegistry
        
        expected_ops = [
            'bleu_sample_filter', 'blocklist_filter', 'cider_sample_filter',
            'mean_word_length_filter', 'ngram_sample_filter', 'special_char_filter',
            'image_aspect_ratio_filter', 'image_nsfw_filter', 'image_size_filter',
            'random_noun', 'remove_repetitions_punctuation', 'remove_stopwords',
            'spelling_correction', 'stemming_lemmatization', 'text_normalization',
            'image_canny', 'image_captioning', 'image_random_crop',
            'image_random_flip', 'video_resize_aspect_ratio'
        ]
        
        missing_ops = []
        for op_name in expected_ops:
            op_class = OperationRegistry.get_operation_class(op_name)
            if op_class is None:
                missing_ops.append(op_name)
                print(f"  ✗ {op_name} - 未在Pipeline中注册")
            else:
                print(f"  ✓ {op_name} - 已注册: {op_class.__name__}")
        
        if missing_ops:
            print(f"\n  警告: {len(missing_ops)} 个算子未注册")
            return False
        
        print(f"\n  所有 {len(expected_ops)} 个算子都已成功注册到Pipeline")
        return True
        
    except Exception as e:
        print(f"  ✗ Pipeline验证失败: {str(e)}")
        return False


def test_params_schema():
    """测试参数Schema定义"""
    print("\n" + "=" * 60)
    print("开始验证参数Schema定义...")
    print("=" * 60)
    
    test_cases = [
        ("BleuSampleFilterOperation", "filtering", ["n_grams", "reference_key", "text_key", "threshold"]),
        ("BlocklistFilterOperation", "filtering", ["blocklist", "max_hits", "match_mode", "text_key"]),
        ("TextNormalizationOperation", "augmentation", ["text_key"]),
        ("ImageAspectRatioFilterOperation", "filtering", ["image_key", "min_ratio", "max_ratio"]),
        ("VideoResizeAspectRatioOperation", "augmentation", ["video_key", "target_aspect_ratio_range"]),
    ]
    
    success_count = 0
    
    for op_name, module, expected_params in test_cases:
        try:
            if module == "filtering":
                exec(f"from multimodal_data_processor.operations.filtering import {op_name}")
            else:
                exec(f"from multimodal_data_processor.operations.augmentation import {op_name}")
            
            # 检查参数是否定义
            for param in expected_params:
                exec(f"assert param in {op_name}.PARAMS_SCHEMA['params'], f'{op_name}缺少参数{{param}}'")
            
            print(f"  ✓ {op_name} - 参数Schema验证通过")
            success_count += 1
            
        except Exception as e:
            print(f"  ✗ {op_name} - 验证失败: {str(e)}")
    
    print(f"\n  {success_count}/{len(test_cases)} 个算子的参数Schema验证通过")
    return success_count == len(test_cases)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("迁移算子验证测试")
    print("=" * 60 + "\n")
    
    results = []
    
    # 测试1: 基本结构
    results.append(("基本结构验证", test_operation_structure()))
    
    # 测试2: Pipeline注册
    results.append(("Pipeline注册验证", test_pipeline_registration()))
    
    # 测试3: 参数Schema
    results.append(("参数Schema验证", test_params_schema()))
    
    # 总结
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    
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
