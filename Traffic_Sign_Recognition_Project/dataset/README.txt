Place your GTSRB dataset here.

Recommended folder layout:
dataset/
  Train/
    00000/
      *.ppm
    00001/
      *.ppm
    ...
  Test/
    00000/
      *.ppm
    00001/
      *.ppm
    ...

The loader also supports the common Kaggle layout:
  Train/<class_id>/*.png or *.ppm
  Test/<class_id>/*.png or *.ppm

For the official GTSRB test set with GT-final_test.csv, see README.md.
