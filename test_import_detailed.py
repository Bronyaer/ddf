import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, '/root/autodl-tmp/DiffusionDrive-main')

def test_import(module_path, description):
    try:
        exec(f"import {module_path}")
        print(f"✓ 成功导入 {description}: {module_path}")
        return True
    except Exception as e:
        print(f"✗ 导入失败 {description}: {module_path}")
        print(f"   错误: {e}")
        return False

# 测试基础导入
print("=== 测试基础导入 ===")
test_import("torch", "PyTorch")
test_import("pytorch_lightning", "PyTorch Lightning")
test_import("hydra", "Hydra")
test_import("omegaconf", "OmegaConf")

# 测试项目内部导入
print("\n=== 测试项目内部导入 ===")
test_import("navsim.agents.abstract_agent", "AbstractAgent")
test_import("navsim.agents.diffusiondrive.transfuser_config", "TransfuserConfig")
test_import("navsim.agents.diffusiondrive.transfuser_model_v2", "TransfuserModel")
test_import("navsim.agents.diffusiondrive.transfuser_callback", "TransfuserCallback")
test_import("navsim.agents.diffusiondrive.transfuser_loss", "TransfuserLoss")
test_import("navsim.agents.diffusiondrive.transfuser_features", "TransfuserFeatures")

# 最后测试TransfuserAgent
print("\n=== 测试TransfuserAgent导入 ===")
try:
    from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
    print("✓ 成功导入TransfuserAgent类!")
except Exception as e:
    print(f"✗ 导入TransfuserAgent失败: {e}")
    import traceback
    traceback.print_exc()