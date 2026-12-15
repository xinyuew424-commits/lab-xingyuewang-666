import unittest
from scripts.v1_eval_utils import box_iou_xywh, coco_style_map50, image_operating_counts


class EvalUtilsTests(unittest.TestCase):
    def test_iou_identical_and_disjoint(self):
        box=[0.5,0.5,0.2,0.2]
        self.assertAlmostEqual(box_iou_xywh(box,box),1.0)
        self.assertEqual(box_iou_xywh(box,[0.1,0.1,0.1,0.1]),0.0)

    def test_one_to_one_operating_point(self):
        box=[0.5,0.5,0.2,0.2]
        gt=[{"class_id":0,"xywh":box}]
        pred=[{"class_id":0,"conf":0.9,"xywh":box},{"class_id":0,"conf":0.8,"xywh":box}]
        self.assertEqual(image_operating_counts(gt,pred,conf_threshold=0.5)[0],(1,1,0))

    def test_ap50_perfect(self):
        box=[0.5,0.5,0.2,0.2]
        gt={"img":[{"class_id":0,"xywh":box}]}
        pred={"img":[{"class_id":0,"conf":0.9,"xywh":box}]}
        score, per_class=coco_style_map50(["img"],gt,pred)
        self.assertAlmostEqual(score,1.0)
        self.assertAlmostEqual(per_class["Bicycle"],1.0)

    def test_max_dets_is_per_image_across_classes(self):
        box=[0.5,0.5,0.2,0.2]
        gt={"img":[{"class_id":0,"xywh":box}]}
        pred={"img":[{"class_id":1,"conf":0.99,"xywh":box},
                     {"class_id":0,"conf":0.80,"xywh":box}]}
        _, per_class=coco_style_map50(["img"],gt,pred,max_dets_per_image=1)
        self.assertAlmostEqual(per_class["Bicycle"],0.0)


if __name__=="__main__":
    unittest.main()
