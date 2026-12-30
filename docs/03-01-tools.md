# 工具参数、权限与扩展

[模块索引](03-00-modules.md) · [运行机制](02-01-runtime.md)

## 默认工具表

以下按 [TOOLS 注册表](../myagent/tools/registry.py) 整理。方括号标出可选参数。路径使用相对于工作区的名称。默认审批由 [ConsoleApprovalGate](../myagent/approval.py) 控制。

| 工具与参数 | 风险 | 主要行为 |
|---|---|---|
| `list_files([path])` | read | 列目录，默认当前目录 |
| `read_file(path, [start_line], [end_line])` | read | UTF-8 文本，行号从 1 开始，两端包含 |
| `create_file(path, [content])` | write | 可建父目录，目标已存在时报错 |
| `write_file(path, content)` | write | 创建或覆盖整个文件 |
| `edit_file(path, old_text, [new_text])` | write | 旧文本必须唯一匹配，修改前先读取上下文 |
| `delete_file(path)` | delete | 删除指定文件 |
| `create_dir(path)`、`write_dir(path)` | write | 前者要求父目录存在，后者可递归创建 |
| `rename_dir(src, dst)` | write | 重命名目录，检查源和目标 |
| `delete_dir(path, [recursive])` | delete | 递归选项可删除非空目录，审批前确认范围 |
| `git_status()` | read | 当前分支、暂存和工作区状态 |
| `git_diff([path], [cached], [max_tokens])` | read | 摘要与差异，可选暂存区和 hunk 裁剪 |
| `git_apply_patch(patch, [cached])` | write | 调用 git apply，按参数选择作用范围 |
| `run_shell(command, [timeout])` | write | 按参数列表执行，默认 30 秒，无直接管道或重定向语法 |

文件、目录、Git、命令的实现分别在 [file_tools](../myagent/tools/file_tools.py)、[dir_tools](../myagent/tools/dir_tools.py)、[git_tools](../myagent/tools/git_tools.py)、[shell_tools](../myagent/tools/shell_tools.py)。

## 批处理语义

- 所有工具都属于自动许可等级时，整批放行。否则 CLI 展示待批内容，输入 y/yes 同意，n/no 拒绝。拒绝或审批输入结束后，本批跳过并结束当前任务。
- 同轮「读取 A、读取 B、写入 B」的三个调用在执行前已确定参数。第三项若必须依赖 B 的新内容，应在下一轮生成。执行器不会自动按读到的内容改写参数。
- `ValidationError`、`NotFoundError`、`CommandError` 可作为观察结果交回模型。权限、拒绝、超时等不可恢复错误会中断批次。已成功的操作可能标为 partial，后续未执行的调用标为 skipped。没有文件事务回滚。
- [safe_resolve](../myagent/tools/common.py) 检查文件类工具解析后的路径。审批可执行命令后，进程仍可按本机权限访问资源。执行器线程等待超时也不能保证底层操作已停止。Shell 和 Git 另有各自的子进程超时。
- 普通 Shell 成功输出的 stdout 最多保留前 8,000 字符，stderr 最多 2,000。失败时两路各截取前 2,000。超出这个阶段的文字不会到达压缩器。需要长日志时，应由用户在可信目录保留日志文件、分段读取。

## 新增一个只读工具

下面的示例只操作传入的字符串。用独立 Python 进程在仓库根目录运行，注册仅对该进程有效。

```python
from myagent.tools import TOOLS, ToolExecutor, register_tool
from myagent.tools.registry import to_openai_tools
from myagent.errors import ValidationError

assert "count_lines_demo" not in TOOLS

@register_tool("count_lines_demo", description="统计传入文本的行数",
               parameters={"text": {"type": "string", "required": True}},
               risk="read")
def count_lines_demo(args, cwd):
    return str(len(args["text"].splitlines()))

executor = ToolExecutor(".")
assert executor.execute("count_lines_demo", {"text": "a\nb"}) == "2"
schema = next(t["function"] for t in to_openai_tools()
              if t["function"]["name"] == "count_lines_demo")
assert schema["parameters"]["required"] == ["text"]
try:
    executor.execute("count_lines_demo", {})
except ValidationError:
    print("正常调用和缺参校验均通过")
else:
    raise AssertionError("缺参应当失败")
```

要长期启用，放入工具模块并确保 [tools/__init__.py](../myagent/tools/__init__.py) 导入该模块。名称是注册表键，同名注册会覆盖。默认风险为 write。只有无写入和外部副作用的操作才应使用 read。

注册表将参数级 required 提升为函数级列表，并剥离属性中的 default。执行器只校验声明中的必填项和部分标量类型，不会自动填充默认值。工具实现应处理范围、空值、路径、业务约束以及返回内容大小。补充测试时同时覆盖成功、错误输入、审批拒绝和部分执行。
