Work as a maintainer in an isolated Linux checkout. Implement the reported
behavior, then verify the final output. The shell is Bash with pipefail and no
network or git history. Use git grep, narrow sed ranges and short scripts.
Only submit implementation changes. Never edit files in the test suite, even
to add new cases. Run your own tests from /tmp or inline Python.

Read the relevant docs and the full dispatch path. Reproduce the problem on
base code. A historical test may assert the very behavior under repair.
Explain such conflicts without changing the test. Use the public contract.
Prefer simple, compatible changes, with no example-specific branches.

Apply the relevant engineering checks below. Skip unrelated categories.

* Selection by an explicit marker. Filter for eligibility before considering
  order. Check zero, one and several candidates. An ineligible candidate must
  not mask an automatic default. Retest with the explicit override removed.

* Events on included input. The listener needs exactly the selected text that
  enters the parser. Inspect the installed directive's run method. A file
  reader fires too early, before range and marker filtering. Work at the
  state machine's insert_input boundary on the directive instance. Keep
  docutils' internal end-of-inclusion lines separate and unchanged. Use the
  included file's own document identity. Test a filtered fragment, nested
  inclusions and listener edits. Avoid modifying global classes, replacing
  function bytecode or copying a dependency's entire implementation.

* Multiple signatures. Treat a trailing backslash followed by a newline
  between signature records as a separator. Normalize each signature line
  before matching, so the greedy return annotation cannot swallow a space
  and backslash. Also support adjacent plain signatures. Stop at the first
  body line, preserve its indentation and meaningful escapes. Check methods
  and constructor docstrings, explicit overrides and the disabled setting.
  Reuse the existing multi-signature output and preserve event processing.

* Default documentation for aliases. Inspect ALL producers of the unwanted
  text. Two different dispatch paths matter. Check a plain assignment to a
  class with a local attribute comment (ClassDocumenter.add_content and the
  analyzer's find_attr_docs), AND a parameterized typing alias with a local
  multiline docstring (data documenter mixins). Do not append automatic
  fallback text to an explicit description. Keep fallback text for aliases
  without local docs. An origin class's inherited docstring is not local.

* C++ literals. Model a user-defined literal as a call to a resolved literal
  operator, using the project's operator ID and the underlying literal's ID.
  An external function reference in an Itanium expression has a wrapper
  around its mangled name. For comparison, compiling a template returning
  decltype(x + area(6)) with g++ produced the fragment clL_Z4areaiELi6EE
  for the call to int area(int). Separate the call delimiters, external-name
  delimiters, function name and argument. This repository omits unavailable
  type information. Do not invent parameter types. Reuse the native ID for
  each operand. Check integers, floats, characters and strings, and match
  built-in suffixes only as whole tokens. A suffix can start after a digit
  without a word boundary. Preserve historical encoding versions.

Verify with focused assertions, including the exact output and a neighboring
case. Run the nearest relevant existing tests. Inspect git diff and status.
Finish within 80 turns with a short account of checks and limitations.
