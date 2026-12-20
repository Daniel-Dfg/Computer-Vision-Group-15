All three used datasets are available at https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/denseMVS.html



## IMPORTANT 

All dataset folders must keep their original name and be put in `/data`.
When downloading and unpacking the datasets, you will see all camera and image files in a single folder named `<dataset_name>/urd/`. 
Please rearrange the files that way : 

- All images in the folder `<dataset_name>/images/` (create the `images` folder yourself);

- All cameras (files with the `.camera` extension) in a folder `<dataset_name>/cameras` (create the `cameras` folder yourself).


For example, downloading _Entry-P10_ gives you a `castle_entry_dense` folder. Its `.png` files should go in `/data/castle_entry_dense/images` and its `.camera` files should go in `/data/castle_entry_dense/cameras`.  

If you wish to change this behavior (e.g change the paths where each dataset is read by our program), you can do it in `/code/image/dataset.py`.

## Download links
- _Fountain-P11_ :https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/fountain_dense.html
- _Herz-Jesu-P8_ : https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/herzjesu_dense.html
- _Entry-P10_ : https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/castle_entry_dense.html
- _Castle-P19_ : https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/castle_dense.html
- _Herz-Jesu-P25_ : https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/herzjesu_dense_large.html
- _Castle-P30_ : https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/multiview/castle_dense_large.html