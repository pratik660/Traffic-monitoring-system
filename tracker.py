from collections import OrderedDict
import numpy as np

class CentroidTracker:
    def __init__(self, maxDisappeared=50):
        self.nextObjectID = 0
        self.objects = OrderedDict()  # objectID -> centroid (x,y)
        self.disappeared = OrderedDict()
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        if objectID in self.objects:
            del self.objects[objectID]
        if objectID in self.disappeared:
            del self.disappeared[objectID]

    def update(self, rects):
        """
        rects: list of (x,y,w,h)
        returns dict: objectID -> centroid
        """
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)
            return self.objects

        # compute centroids
        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (x,y,w,h)) in enumerate(rects):
            cX = int(x + w/2.0)
            cY = int(y + h/2.0)
            inputCentroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for i in range(len(inputCentroids)):
                self.register(tuple(inputCentroids[i]))
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())
            # compute distance matrix
            D = np.linalg.norm(np.array(objectCentroids)[:, None] - inputCentroids[None, :], axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for (r, c) in zip(rows, cols):
                if r in usedRows or c in usedCols:
                    continue
                objectID = objectIDs[r]
                self.objects[objectID] = tuple(inputCentroids[c])
                self.disappeared[objectID] = 0
                usedRows.add(r)
                usedCols.add(c)

            unusedRows = set(range(0, D.shape[0])) - usedRows
            unusedCols = set(range(0, D.shape[1])) - usedCols

            for r in unusedRows:
                objectID = objectIDs[r]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.maxDisappeared:
                    self.deregister(objectID)

            for c in unusedCols:
                self.register(tuple(inputCentroids[c]))

        return self.objects
