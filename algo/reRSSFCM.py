import time
import numpy as np
from .MYFCM import *

class SSSiRFCM(FCM): # m should(i mean must) be equal to 2

  def __init__(self, c, m=2, max_iter=1000, eps=1e-5,alpha = 1, p = 10):
    super().__init__(c=c, m=m, max_iter=max_iter, eps=eps)
    self.u_bar = None
    self.alpha = alpha
    self.m = 2
    self.p = p

#as the u matrix in the paper has (CxN) shape, i override the init u method so the shape of u will be cxn  instead of nxc in our base fcm code
  def initialize_U(self, data : np.ndarray)-> np.ndarray:
    n=data.shape[0] #lấy số lượng điểm dữ liệu
    np.random.seed(seed=42)
    U = np.random.rand(self.c, n)
    U = U/np.sum(U, axis=0, keepdims=True)
    return U

  def compute_Si(self, U, p):
    # U shape: (C, N)
    c, n = U.shape
    Si = np.zeros(self.c)
    
    # Tìm cụm mà mỗi điểm dữ liệu thuộc về (argmax theo chiều dọc - axis 0)
    cluster_assignments = np.argmax(U, axis=0) # Sửa axis=1 thành axis=0

    n_pow_p = n ** p
    # Lấy giá trị membership cao nhất của mỗi điểm
    U_by_cluster = U[cluster_assignments, np.arange(n)]

    Si_term = 1 + U_by_cluster / n_pow_p
    np.add.at(Si, cluster_assignments, Si_term)

    Si = Si / n
    return Si[:, None] # Trả về (C, 1)

  def compute_rho(self, U, Si):
    # U shape: (C, N), Si shape: (C, 1)
    cluster_assignments = np.argmax(U, axis=0) # Sửa axis=1 thành axis=0
    
    one_minus_Si = 1.0 - Si.flatten() # Shape (C,)
    rho = one_minus_Si[cluster_assignments] # Mỗi điểm nhận giá trị rho của cụm nó thuộc về
    return rho[None, :]  # Trả về (1, N) để broadcast được với U (C, N)

  def pj_derivative(self):
    # U shape: (C, N)
    c, n = self.U.shape
    d_rho = np.zeros((self.c, n)) # Sửa (n, c) thành (c, n)
    cluster_assignments = np.argmax(self.U, axis=0)
    
    const = -1.0 / (n ** (self.p + 1))
    d_rho[cluster_assignments, np.arange(n)] = const
    return d_rho

  def init_u_bar(self, labels):
      # khởi tạo mảng 0 có shape NxC
      self.u_bar = np.zeros(( self.c,len(labels)))
      # xét từng phần tử có nhãn thì gán tương ứng điểm dữ liệu cho tâm cụm = 1
      for index, val in enumerate(labels):
          if val != -1:
              self.u_bar[val][index] = 1
      return self.u_bar

  def calculate_V(self, data):
    # self.U: (C, N), self.u_bar: (C, N)
    um = self.U**self.m
    uum = np.abs(self.U - self.u_bar)**self.m
    weight = um + self.alpha * uum # Shape: (C, N)
    
     #(C, N) @ (N, D) -> (C, D)
    numerator = weight @ data 
    #  (C, 1)
    denominator = np.sum(weight, axis=1, keepdims=True)
    
    return numerator / denominator # Kết quả trả về (C, D)
  
  def update_membership_matrix(self, data):
    # data: (N, D), self.V: (C, D), self.u_bar: (C, N)
    dist_sq = cdist(data, self.V, metric="sqeuclidean").T # Chuyển thành (C, N)
    dist_sq = np.fmax(dist_sq, 1e-10)

    left = (self.alpha * self.u_bar) / (1 + self.alpha)

    si = self.compute_Si(self.U, self.p) # (C, 1)
    rho = self.compute_rho(self.U, si)   # (1, N)
    
    # mid_nume shape: (1, N)
    mid_nume = rho - (self.alpha / (1 + self.alpha)) * np.sum(self.u_bar, axis=0, keepdims=True)

    d_rho = self.pj_derivative() # (C, N)
    # Tổng theo axis=0 để gom các cụm lại cho mỗi điểm dữ liệu: (1, N)
    mid_denom = np.sum((1 - d_rho) / dist_sq, axis=0, keepdims=True)

    mid = mid_nume / mid_denom # (1, N)
    right = (1 - d_rho) / dist_sq # (C, N)

    return left + mid * right # (C, N)

  def fit(self, data, labels = None):
      self.u_bar = self.init_u_bar(labels=labels)
      self.U = self.initialize_U(data)

      step = 0
      start_time = time.time()
      for i in range(self.max_iter):
          U_old = self.U.copy()
          self.V = self.calculate_V(data)
          self.U = self.update_membership_matrix(data)

          if np.linalg.norm(self.U - U_old) < self.eps:
                step = i + 1
                break
          step = i + 1
      self.process_time = time.time() - start_time
      outlabels = np.argmax(self.U, axis=1)
      return self.V, self.U, outlabels, step
  













class SSNrRFCM(FCM):
   def __init__(self, c, m=2, max_iter=1000, eps=1e-5, p=10, nr_alpha=4, si_alpha = 1,beta=1):
      super().__init__(c, m, max_iter, eps)
      self.p = p
      self.nr_alpha = nr_alpha
      self.beta = beta
      self.u_bar = None
      self.si_alpha = si_alpha
   
   
   def init_u_bar(self, labels):
        # khởi tạo mảng 0 có shape cxn
        self.u_bar = np.zeros(( self.c,len(labels)))
        # xét từng phần tử có nhãn thì gán tương ứng điểm dữ liệu cho tâm cụm = 1
        for index, val in enumerate(labels):
            if val != -1:
                self.u_bar[val][index]  = 1
        return self.u_bar

   def compute_sij(self, X, V):
       # Eq (72) - Standard FCM membership with Squared Distance
       dist_sq = cdist(X, V, metric='sqeuclidean')
       dist_sq = np.fmax(dist_sq, 1e-10)
       inv_dist_pow = dist_sq ** (-1 / (self.m - 1))
       return inv_dist_pow / division_by_zero(np.sum(inv_dist_pow, axis=1, keepdims=True))

   def compute_omega_sq(self, s_ij, X, V):
       # Eq (71) -> Returns omega squared
       dist_sq = cdist(X, V, metric='sqeuclidean')

       s_ij_m = s_ij ** self.m
       numerator = np.sum(s_ij_m * dist_sq, axis=0, keepdims=True)
       denominator = self.nr_alpha * np.sum(s_ij_m, axis=0, keepdims=True)

       return numerator / division_by_zero(denominator)  # Shape (1, C)

   def f_func(self, dist_sq, omega_sq):
       # Eq (69)
       # Ensure we don't divide by zero if omega is too small
       omega_sq = np.fmax(omega_sq, 1e-10)
       return 1 - np.exp(-dist_sq / omega_sq)

   def f_prime(self, dist_sq, omega_sq):
       # Eq (70)
       omega_sq = np.fmax(omega_sq, 1e-10)
       return (1 / omega_sq) * np.exp(-dist_sq / omega_sq)
  
   def calculate_V(self, data):
    # self.U: (C, N), self.u_bar: (C, N)
    s = self.compute_sij(data, self.V) # Thường trả về (N, C), cần .T nếu dùng (C, N)
    s = s.T 
    
    omega_sq = self.compute_omega_sq(s.T, data, self.V) # (1, C)
    dist_sq = cdist(data, self.V, metric="sqeuclidean").T # (C, N)
    
    # f_prime cần omega_sq (1, C) broadcast với dist_sq (C, N)
    f_d = self.f_prime(dist_sq, omega_sq.T) 
    
    # tmp shape: (C, N)
    tmp = (self.U**self.m + self.beta * (self.U - self.u_bar)**self.m) * f_d
    
    numerator = tmp @ data # (C, N) @ (N, D) -> (C, D)
    denominator = np.sum(tmp, axis=1, keepdims=True) # (C, 1)
    return numerator / denominator

   def update_membership_matrix(self, data):
    # self.u_bar: (C, N)
    beta = self.beta
    sij = self.compute_sij(data, self.V)
    omega_sq = self.compute_omega_sq(sij, data, self.V) # (1, C)
    
    dis_matrix = cdist(data, self.V, metric="sqeuclidean").T # (C, N)
    
    left = (beta * self.u_bar) / (1 + beta)
    
    # mid_numerator:  -> (1, N)
    mid_numerator = 1 - (beta / (1 + beta)) * np.sum(self.u_bar, axis=0, keepdims=True)
    
    # f_func nhận (C, N) và (C, 1) -> (C, N)
    val_f = self.f_func(dis_matrix, omega_sq.T)
    val_f = np.fmax(val_f, 1e-10)
    
    # mid_denominator:  -> (1, N)
    mid_denominator = np.sum(1 / val_f, axis=0, keepdims=True)
    
    mid = mid_numerator / mid_denominator # (1, N) / (1, N) -> OK
    right = 1 / val_f # (C, N)
    
    return left + mid * right # (C, N)
   
   def fit(self, data, labels=None):
      self.u_bar = self.init_u_bar(labels=labels)
      # Khởi tạo bằng SSSiRFCM
      si = SSSiRFCM(c=self.c, m=self.m, max_iter=self.max_iter, eps=self.eps, p=self.p, alpha=self.si_alpha)
      si.fit(data, labels=labels)
      self.U = si.U.copy()
      self.V = si.V.copy()
      final_steps = self.max_iter
      start_time = time.time()
      
      for i in range(self.max_iter):
          U_old = self.U.copy()
          self.U = self.update_membership_matrix(data)
          self.V = self.calculate_V(data)
          
          # Kiểm tra hội tụ
          if np.linalg.norm(self.U - U_old) < self.eps:
                final_steps = i + 1
                break
                
      self.process_time = time.time() - start_time
      
      # QUAN TRỌNG: U có shape (C, N), nên argmax phải theo axis=0
      outlabels = np.argmax(self.U, axis=0) 
      
      return self.V, self.U, outlabels, final_steps



      