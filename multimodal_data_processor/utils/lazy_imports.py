"""
按需加载工具模块

提供延迟加载外部依赖的功能，避免在模块导入时立即加载 heavy 依赖。
"""
import threading
from typing import Optional, Any


class LazyNLPBackend:
    """NLP后端的延迟加载器
    
    按需加载nltk和jieba等NLP库，避免模块导入时的性能开销。
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        # 缓存模块
        self._nltk: Optional[Any] = None
        self._jieba: Optional[Any] = None
        self._wordnet: Optional[Any] = None
        self._nltk_ngrams: Optional[Any] = None
        self._stopwords: Optional[Any] = None
        self._pos_tag: Optional[Any] = None
        self._word_tokenize: Optional[Any] = None
        self._averaged_perceptron_tagger: Optional[Any] = None
        self._averaged_perceptron_tagger_eng: Optional[Any] = None
        
        # PorterStemmer和WordNetLemmatizer实例
        self._porter_stemmer: Optional[Any] = None
        self._wordnet_lemmatizer: Optional[Any] = None
        
        self._initialized = True
    
    def ensure_nltk(self) -> bool:
        """确保nltk已加载
        
        Returns:
            bool: nltk是否可用
        """
        if self._nltk is None:
            try:
                import nltk
                self._nltk = nltk
            except ImportError:
                self._nltk = False
        return self._nltk is not False
    
    def ensure_jieba(self) -> bool:
        """确保jieba已加载
        
        Returns:
            bool: jieba是否可用
        """
        if self._jieba is None:
            try:
                import jieba
                self._jieba = jieba
            except ImportError:
                self._jieba = False
        return self._jieba is not False
    
    def ensure_nltk_data(self, data_name: str) -> bool:
        """确保nltk数据已下载
        
        Args:
            data_name: 数据包名称，如 'tokenizers/punkt'
            
        Returns:
            bool: 数据是否可用
        """
        if not self.ensure_nltk():
            return False
        
        try:
            self._nltk.data.find(data_name)
            return True
        except LookupError:
            try:
                self._nltk.download(data_name, quiet=True)
                return True
            except Exception:
                return False
    
    def get_nltk(self) -> Optional[Any]:
        """获取nltk模块
        
        Returns:
            nltk模块或None（如果不可用）
        """
        if self.ensure_nltk():
            return self._nltk
        return None
    
    def get_jieba(self) -> Optional[Any]:
        """获取jieba模块
        
        Returns:
            jieba模块或None（如果不可用）
        """
        if self.ensure_jieba():
            return self._jieba
        return None
    
    def get_wordnet(self) -> Optional[Any]:
        """获取wordnet模块
        
        Returns:
            wordnet模块或None（如果不可用）
        """
        if self._wordnet is None:
            if self.ensure_nltk_data('corpora/wordnet'):
                from nltk.corpus import wordnet
                self._wordnet = wordnet
            else:
                self._wordnet = False
        return self._wordnet if self._wordnet is not False else None
    
    def get_ngrams(self) -> Optional[Any]:
        """获取ngrams函数
        
        Returns:
            ngrams函数或None（如果不可用）
        """
        if self._nltk_ngrams is None:
            if self.ensure_nltk():
                from nltk.util import ngrams as nltk_ngrams
                self._nltk_ngrams = nltk_ngrams
            else:
                self._nltk_ngrams = False
        return self._nltk_ngrams if self._nltk_ngrams is not False else None
    
    def get_stopwords(self) -> Optional[Any]:
        """获取stopwords模块
        
        Returns:
            stopwords模块或None（如果不可用）
        """
        if self._stopwords is None:
            if self.ensure_nltk_data('corpora/stopwords'):
                from nltk.corpus import stopwords
                self._stopwords = stopwords
            else:
                self._stopwords = False
        return self._stopwords if self._stopwords is not False else None
    
    def get_pos_tag(self) -> Optional[Any]:
        """获取pos_tag函数
        
        Returns:
            pos_tag函数或None（如果不可用）
        """
        if self._pos_tag is None:
            if self.ensure_nltk():
                from nltk import pos_tag
                self._pos_tag = pos_tag
            else:
                self._pos_tag = False
        return self._pos_tag if self._pos_tag is not False else None
    
    def get_word_tokenize(self) -> Optional[Any]:
        """获取word_tokenize函数
        
        Returns:
            word_tokenize函数或None（如果不可用）
        """
        if self._word_tokenize is None:
            if self.ensure_nltk_data('tokenizers/punkt'):
                from nltk import word_tokenize
                self._word_tokenize = word_tokenize
            else:
                self._word_tokenize = False
        return self._word_tokenize if self._word_tokenize is not False else None
    
    def get_porter_stemmer(self) -> Optional[Any]:
        """获取PorterStemmer实例
        
        Returns:
            PorterStemmer实例或None（如果不可用）
        """
        if self._porter_stemmer is None:
            if self.ensure_nltk():
                from nltk.stem import PorterStemmer
                self._porter_stemmer = PorterStemmer()
            else:
                self._porter_stemmer = False
        return self._porter_stemmer if self._porter_stemmer is not False else None
    
    def get_wordnet_lemmatizer(self) -> Optional[Any]:
        """获取WordNetLemmatizer实例
        
        Returns:
            WordNetLemmatizer实例或None（如果不可用）
        """
        if self._wordnet_lemmatizer is None:
            if self.ensure_nltk_data('corpora/wordnet'):
                from nltk.stem import WordNetLemmatizer
                self._wordnet_lemmatizer = WordNetLemmatizer()
            else:
                self._wordnet_lemmatizer = False
        return self._wordnet_lemmatizer if self._wordnet_lemmatizer is not False else None
    
    def word_tokenize(self, text: str) -> list:
        """分词（带降级方案）
        
        Args:
            text: 输入文本
            
        Returns:
            分词结果列表
        """
        tokenizer = self.get_word_tokenize()
        if tokenizer:
            return tokenizer(text)
        # 降级方案
        return text.split()
    
    def pos_tag(self, tokens: list) -> list:
        """词性标注（带降级方案）
        
        Args:
            tokens: 分词列表
            
        Returns:
            标注结果列表
        """
        tagger = self.get_pos_tag()
        if tagger:
            return tagger(tokens)
        # 降级方案：所有词标记为名词
        return [(token, 'NN') for token in tokens]
    
    def jieba_cut(self, text: str) -> list:
        """jieba分词（带降级方案）
        
        Args:
            text: 输入文本
            
        Returns:
            分词结果列表
        """
        jieba = self.get_jieba()
        if jieba:
            return list(jieba.cut(text))
        # 降级方案：按字符分词
        return list(text)


# 全局单例实例
_nlp_backend: Optional[LazyNLPBackend] = None


def get_nlp_backend() -> LazyNLPBackend:
    """获取NLP后端实例（单例）
    
    Returns:
        LazyNLPBackend实例
    """
    global _nlp_backend
    if _nlp_backend is None:
        _nlp_backend = LazyNLPBackend()
    return _nlp_backend


# 便捷的导入函数
def ensure_nltk() -> bool:
    """确保nltk可用"""
    return get_nlp_backend().ensure_nltk()


def ensure_jieba() -> bool:
    """确保jieba可用"""
    return get_nlp_backend().ensure_jieba()


def ensure_nltk_data(data_name: str) -> bool:
    """确保nltk数据已下载"""
    return get_nlp_backend().ensure_nltk_data(data_name)


# 降级方案工具函数
def simple_tokenize(text: str) -> list:
    """简单分词（降级方案）"""
    return text.lower().split()


def simple_ngrams(tokens: list, n: int) -> list:
    """简单ngram生成（降级方案）"""
    if len(tokens) < n:
        return []
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def get_default_stopwords() -> set:
    """获取默认停用词集合（降级方案）"""
    return {
        'the', 'is', 'at', 'which', 'that', 'and', 'or', 'a', 'an', 
        'in', 'on', 'of', 'to', 'for', 'with', 'as', 'by', 'from',
        'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had'
    }




class LazyCV2Backend:
    """CV2后端的延迟加载器

    按需加载cv2库，避免模块导入时的性能开销。
    主要用于图像和视频处理操作。
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:  # 双重检查锁定
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # 缓存cv2模块
        self._cv2: Optional[Any] = None

        self._initialized = True

    def ensure_cv2(self) -> bool:
        """确保cv2已加载

        Returns:
            bool: cv2是否可用
        """
        if self._cv2 is None:
            try:
                import cv2
                self._cv2 = cv2
            except ImportError:
                self._cv2 = False
        return self._cv2 is not False

    def get_cv2(self) -> Optional[Any]:
        """获取cv2模块

        Returns:
            cv2模块或None（如果不可用）
        """
        if self.ensure_cv2():
            return self._cv2
        return None

    def imread(self, path: str, flags: int = None) -> Optional[Any]:
        """读取图像（带降级方案）

        Args:
            path: 图像路径
            flags: 读取标志（如cv2.IMREAD_GRAYSCALE）

        Returns:
            图像数组或None
        """
        cv2 = self.get_cv2()
        if cv2:
            if flags is not None:
                return cv2.imread(path, flags)
            return cv2.imread(path)
        return None

    def imwrite(self, path: str, image: Any) -> bool:
        """保存图像

        Args:
            path: 输出路径
            image: 图像数组

        Returns:
            是否成功
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.imwrite(path, image)
        return False

    def Canny(self, image: Any, threshold1: int, threshold2: int) -> Optional[Any]:
        """Canny边缘检测

        Args:
            image: 输入图像
            threshold1: 低阈值
            threshold2: 高阈值

        Returns:
            边缘图像或None
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.Canny(image, threshold1, threshold2)
        return None

    def flip(self, image: Any, flipCode: int) -> Optional[Any]:
        """翻转图像

        Args:
            image: 输入图像
            flipCode: 0=垂直, 1=水平, -1=两者

        Returns:
            翻转后的图像或None
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.flip(image, flipCode)
        return None

    def cvtColor(self, image: Any, code: int) -> Optional[Any]:
        """颜色空间转换

        Args:
            image: 输入图像
            code: 颜色转换代码（如cv2.COLOR_GRAY2BGR）

        Returns:
            转换后的图像或None
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.cvtColor(image, code)
        return None

    def VideoCapture(self, path: str) -> Optional[Any]:
        """打开视频文件

        Args:
            path: 视频路径

        Returns:
            VideoCapture对象或None
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.VideoCapture(path)
        return None

    def VideoWriter(self, path: str, fourcc: Any, fps: float, frameSize: tuple) -> Optional[Any]:
        """创建视频写入器

        Args:
            path: 输出路径
            fourcc: 编码器
            fps: 帧率
            frameSize: 帧尺寸

        Returns:
            VideoWriter对象或None
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.VideoWriter(path, fourcc, fps, frameSize)
        return None

    def VideoWriter_fourcc(self, c1: str, c2: str, c3: str, c4: str) -> Optional[Any]:
        """创建fourcc代码

        Args:
            c1-c4: 四个字符

        Returns:
            fourcc代码或None
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.VideoWriter_fourcc(c1, c2, c3, c4)
        return None

    def copyMakeBorder(self, image: Any, top: int, bottom: int, left: int, right: int,
                       borderType: int, value: Any = None) -> Optional[Any]:
        """添加边框

        Args:
            image: 输入图像
            top, bottom, left, right: 边框宽度
            borderType: 边框类型
            value: 填充值

        Returns:
            添加边框后的图像或None
        """
        cv2 = self.get_cv2()
        if cv2:
            if value is not None:
                return cv2.copyMakeBorder(image, top, bottom, left, right, borderType, value=value)
            return cv2.copyMakeBorder(image, top, bottom, left, right, borderType)
        return None

    def resize(self, image: Any, dsize: tuple) -> Optional[Any]:
        """调整图像大小

        Args:
            image: 输入图像
            dsize: 目标尺寸(width, height)

        Returns:
            调整后的图像或None
        """
        cv2 = self.get_cv2()
        if cv2:
            return cv2.resize(image, dsize)
        return None

    # 常量访问
    @property
    def IMREAD_GRAYSCALE(self) -> int:
        """灰度读取标志"""
        cv2 = self.get_cv2()
        if cv2:
            return cv2.IMREAD_GRAYSCALE
        return 0

    @property
    def COLOR_GRAY2BGR(self) -> int:
        """灰度转BGR标志"""
        cv2 = self.get_cv2()
        if cv2:
            return cv2.COLOR_GRAY2BGR
        return 8

    @property
    def BORDER_CONSTANT(self) -> int:
        """常量边框标志"""
        cv2 = self.get_cv2()
        if cv2:
            return cv2.BORDER_CONSTANT
        return 0

    @property
    def CAP_PROP_FPS(self) -> int:
        """FPS属性"""
        cv2 = self.get_cv2()
        if cv2:
            return cv2.CAP_PROP_FPS
        return 5

    @property
    def CAP_PROP_FRAME_WIDTH(self) -> int:
        """帧宽度属性"""
        cv2 = self.get_cv2()
        if cv2:
            return cv2.CAP_PROP_FRAME_WIDTH
        return 3

    @property
    def CAP_PROP_FRAME_HEIGHT(self) -> int:
        """帧高度属性"""
        cv2 = self.get_cv2()
        if cv2:
            return cv2.CAP_PROP_FRAME_HEIGHT
        return 4

    @property
    def CAP_PROP_FRAME_COUNT(self) -> int:
        """帧数属性"""
        cv2 = self.get_cv2()
        if cv2:
            return cv2.CAP_PROP_FRAME_COUNT
        return 7


# 全局CV2单例实例
_cv2_backend: Optional[LazyCV2Backend] = None


def get_cv2_backend() -> LazyCV2Backend:
    """获取CV2后端实例（单例）

    Returns:
        LazyCV2Backend实例
    """
    global _cv2_backend
    if _cv2_backend is None:
        _cv2_backend = LazyCV2Backend()
    return _cv2_backend


def ensure_cv2() -> bool:
    """确保cv2可用"""
    return get_cv2_backend().ensure_cv2()
