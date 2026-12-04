import numpy as np


class NavigationMetrics:
    """Tracks robot navigation and task visitation behavior."""

    def __init__(self, size):
        self.heatmap = np.zeros((size, size), dtype=int)
        self.total_moves = 0
        self.approach_moves = 0
        self.task_visits = 0
        self.task_occupancy = 0
        self.total_observations = 0

    @staticmethod
    def distance_to_task(position, task):
        """Manhattan distance to the nearest cell of a task."""
        y, x = position

        dy = max(task.y1 - y, 0, y - (task.y1 + task.n - 1))
        dx = max(task.x1 - x, 0, x - (task.x1 + task.n - 1))

        return dy + dx

    def update(self, before, after, tasks, view):
        radius = view // 2

        for robot_id, position in after.items():
            previous = before[robot_id]

            self.heatmap[position] += 1
            self.total_observations += 1

            inside_task = any(
                self.distance_to_task(position, task) == 0
                for task in tasks.values()
            )

            if inside_task:
                self.task_occupancy += 1

            for task in tasks.values():
                old_distance = self.distance_to_task(previous, task)
                new_distance = self.distance_to_task(position, task)

                if old_distance > 0 and new_distance == 0:
                    self.task_visits += 1

            visible_tasks = [
                task for task in tasks.values()
                if max(
                    task.y1 - previous[0],
                    previous[0] - (task.y1 + task.n - 1),
                    task.x1 - previous[1],
                    previous[1] - (task.x1 + task.n - 1),
                    0
                ) <= radius
            ]

            if visible_tasks and previous != position:
                target = min(
                    visible_tasks,
                    key=lambda task: self.distance_to_task(previous, task)
                )

                old_distance = self.distance_to_task(previous, target)
                new_distance = self.distance_to_task(position, target)

                if old_distance > 0:
                    self.total_moves += 1

                    if new_distance < old_distance:
                        self.approach_moves += 1

    def summary(self):
        return {
            "approach_rate": (
                100 * self.approach_moves / max(1, self.total_moves)
            ),
            "task_visits": self.task_visits,
            "task_occupancy_rate": (
                100 * self.task_occupancy /
                max(1, self.total_observations)
            ),
            "unique_cells_visited": int(np.count_nonzero(self.heatmap))
        }