class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = {}
        self.order = []

    def get(self, key: int) -> int:
        if key not in self.data:
            return -1
        self.order.append(key)
        return self.data[key]

    def put(self, key: int, value: int) -> None:
        if key in self.data:
            self.data[key] = value
            return
        if len(self.data) >= self.capacity:
            victim = self.order.pop(0)
            self.data.pop(victim, None)
        self.data[key] = value
        self.order.append(key)
