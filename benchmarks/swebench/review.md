Before submitting, do one independent review. Inspect your implementation diff.
Apply the relevant check from this list with a concrete assertion, fixing any
defect it reveals.

- For filtered input, compare the complete listener argument to the selected
  lines, including leading empty lines. Confirm edited text reaches the parser.
  Calling the listener on the full file before slicing does not qualify.
- For multiline signatures, construct two annotated constructor signatures
  separated by a space, chr(92), and a newline. Check both emitted headers
  character-for-character with no delimiter in the return annotation.
- For aliases, set Alternate = Original where Original is an ordinary class.
  Put a local documentation comment above Alternate and inspect the rendered
  output. Check the fallback disappears. Also check a typing alias and an
  undocumented alias. Verify both the class and data paths.
- For expression IDs, compare against the independent compiler example.
  A bare operator ID as the callee omits the external-name wrapper. Verify
  the underlying literal keeps its own ID and test full serialization.
- For an explicit marker, verify the implicit case with competing inputs.

Respect the original budget. Submit only implementation files. Leave the test
suite untouched, run the relevant checks and summarize the results.
