# Task: rate limiter

`textkit.RateLimiter(limit, window)` must allow at most `limit` requests in any
window of `window` seconds. `allow(now)` returns True if the request is accepted.

Semantics: a request at time `now` is allowed if fewer than `limit` accepted
requests fall in the interval `(now - window, now]`. A denied request must not be
recorded.

Run the tests, fix the implementation, and finish when pytest passes.
Do not modify the tests.
