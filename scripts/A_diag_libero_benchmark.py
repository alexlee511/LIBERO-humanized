import inspect
from libero.libero.benchmark import get_benchmark

def dump_obj(obj, name="obj"):
    print(f"\n===== {name} type: {type(obj)} =====")
    # 只印出跟 task/env 有關的名字，避免太長
    keys = [k for k in dir(obj) if any(s in k.lower() for s in ["task", "env", "suite", "name", "list", "all"])]
    print("Filtered attrs/methods:", keys)

    # 若有 tasks 之類的容器，印 type + 前幾個 key
    for cand in ["tasks", "_tasks", "TASKS", "task_registry", "_task_registry", "task_dict", "_task_dict"]:
        if hasattr(obj, cand):
            v = getattr(obj, cand)
            print(f"\n[{cand}] type={type(v)}")
            try:
                if isinstance(v, dict):
                    ks = list(v.keys())
                    print(f"  dict keys (first 50): {ks[:50]}")
                else:
                    # list/tuple/set
                    if hasattr(v, "__len__"):
                        print("  len =", len(v))
                    if hasattr(v, "__iter__"):
                        vv = list(v)
                        print(f"  items (first 50): {vv[:50]}")
            except Exception as e:
                print("  (cannot inspect)", repr(e))

    # 印出看起來像取 task 的方法簽名
    for fn_name in ["get_task", "get_task_by_name", "make_env", "create_env", "get_env"]:
        if hasattr(obj, fn_name):
            fn = getattr(obj, fn_name)
            try:
                print(f"\nSignature {fn_name}:", inspect.signature(fn))
            except Exception:
                print(f"\nSignature {fn_name}: (cannot get signature)")
            try:
                print(f"Source {fn_name} (first 20 lines):")
                src = inspect.getsource(fn).splitlines()[:20]
                for line in src:
                    print("  " + line)
            except Exception:
                pass

def main():
    suite = "libero_10"
    benchmark = get_benchmark(suite)
    dump_obj(benchmark, f"benchmark[{suite}]")

    # 也順便試著印 benchmark 裡可能的可用 task 名稱（如果存在某個 list）
    for cand in ["task_names", "_task_names", "TASK_NAMES", "all_task_names", "ALL_TASK_NAMES"]:
        if hasattr(benchmark, cand):
            v = getattr(benchmark, cand)
            try:
                print(f"\n[{cand}] type={type(v)}")
                if callable(v):
                    out = v()
                else:
                    out = v
                out = list(out)
                print(f"  len={len(out)} first 50={out[:50]}")
            except Exception as e:
                print("  (cannot read)", repr(e))

if __name__ == "__main__":
    main()
