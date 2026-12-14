# Task: geometry area bug

The `geometry` package has failing tests.

`geometry.circle.area(r)` must return `math.pi * r * r` (not the circumference).
`geometry.circle.circumference(r)` must return `2 * math.pi * r`.
The report module must keep using these functions.

Find the bug, patch it, and run the whole test suite. Do not modify the tests.
Finish only when pytest passes.
